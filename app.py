"""
Northbridge Bank - Credit Risk Natural-Language Query Engine (Streamlit)

Converted from the Project 3 notebook. The pipeline logic, SQL templates,
verified query library, prompts and validation checks are carried over from the
notebook; only the I/O layer (credentials, UI, display, audit log) is new.

Required files next to this app.py:
  - credit_risk_portfolio.db   (SQLite database, opened read-only)
  - test_queries.csv           (ground-truth test cases)

Credentials (first match wins):
  1. Streamlit secrets  -> OPENAI_API_KEY, OPENAI_API_BASE
  2. Environment variables -> OPENAI_API_KEY, OPENAI_API_BASE (or OPENAI_BASE_URL)
  3. config.json (same format as the notebook; local use only, never commit it)
"""

import json
import os
import re
import sqlite3
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sqlparse
import streamlit as st
from langchain_openai import ChatOpenAI

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Credit Risk Query Engine",
    page_icon="🏦",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "credit_risk_portfolio.db"
TEST_CSV_PATH = BASE_DIR / "test_queries.csv"
CONFIG_PATH = BASE_DIR / "config.json"
AUDIT_LOG_PATH = BASE_DIR / "audit_log.jsonl"

# ---------------------------------------------------------------------------
# Database schema provided to the LLM in the prompts
# ---------------------------------------------------------------------------
database_schema = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""

# ---------------------------------------------------------------------------
# Verified Query Template Library
# ---------------------------------------------------------------------------

# VQ1: Sector-wise Outstanding and NPA Breakdown
sql_1 = """
SELECT
    s.sector_name,
    ROUND(SUM(l.total_outstanding) / 1000000.0, 2) AS total_outstanding_mn,
    ROUND(SUM(CASE WHEN l.asset_classification IN ('Substandard', 'Doubtful', 'Loss')
                   THEN l.total_outstanding ELSE 0 END) / 1000000.0, 2) AS npa_exposure_mn
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
GROUP BY s.sector_name
ORDER BY total_outstanding_mn DESC
"""

# VQ2: Portfolio Outstanding by Loan Category
sql_2 = """
SELECT
    loan_category,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_outstanding_mn,
    COUNT(*) AS loan_count
FROM loan_master
GROUP BY loan_category
ORDER BY total_outstanding_mn DESC
"""

# VQ3: IFRS 9 Stage-wise ECL Summary
sql_3 = """
SELECT
    ifrs9_stage,
    COUNT(*) AS loan_count,
    ROUND(SUM(ead_amount) / 1000000.0, 2) AS total_ead_mn,
    ROUND(SUM(ecl_amount) / 1000000.0, 2) AS total_ecl_mn
FROM provisioning
WHERE reporting_date = '2025-09-30'
GROUP BY ifrs9_stage
ORDER BY ifrs9_stage
"""

# VQ4: Provision Coverage Ratio by Sector
sql_4 = """
SELECT
    s.sector_name,
    ROUND(AVG(p.provision_coverage_ratio), 2) AS avg_provision_coverage_ratio
FROM provisioning p
JOIN loan_master l ON p.loan_account_number = l.loan_account_number
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE p.reporting_date = '2025-09-30'
GROUP BY s.sector_name
ORDER BY avg_provision_coverage_ratio DESC
"""

# VQ5: Top 10 Loan Exposures
sql_5 = """
SELECT
    l.loan_account_number,
    l.borrower_name,
    s.sector_name,
    ROUND(l.total_outstanding / 1000000.0, 2) AS total_outstanding_mn,
    l.asset_classification
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
ORDER BY l.total_outstanding DESC
LIMIT 10
"""

# VQ6: Top 5 Business Group Exposures
sql_6 = """
SELECT
    group_name,
    COUNT(DISTINCT loan_account_number) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_outstanding_mn
FROM loan_master
WHERE group_name IS NOT NULL
GROUP BY group_name
ORDER BY SUM(total_outstanding) DESC
LIMIT 5
"""

# VQ7: All Overdue Loan Accounts
sql_7 = """
SELECT
    l.loan_account_number,
    l.borrower_name,
    s.sector_name,
    ROUND(l.total_outstanding / 1000000.0, 2) AS total_outstanding_mn,
    l.days_past_due,
    l.asset_classification
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE l.days_past_due > 0
ORDER BY l.days_past_due DESC
"""

# VQ8: DPD Bucket Distribution
sql_8 = """
SELECT
    CASE
        WHEN days_past_due = 0 THEN '0 (Current)'
        WHEN days_past_due BETWEEN 1 AND 30 THEN '1-30'
        WHEN days_past_due BETWEEN 31 AND 60 THEN '31-60'
        WHEN days_past_due BETWEEN 61 AND 90 THEN '61-90'
        ELSE '90+'
    END AS dpd_bucket,
    COUNT(*) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_outstanding_mn
FROM loan_master
GROUP BY dpd_bucket
ORDER BY MIN(days_past_due)
"""

# VQ9: Latest Rating Downgrades
sql_9 = """
SELECT
    borrower_id,
    previous_rating,
    internal_rating AS current_internal_rating,
    pd_estimate
FROM borrower_rating
WHERE rating_date = '2025-09-30'
  AND rating_direction = 'Downgraded'
ORDER BY pd_estimate DESC, borrower_id
"""

# VQ10: ECL Trend Across Reporting Quarters
sql_10 = """
SELECT
    reporting_date,
    ROUND(SUM(ecl_amount) / 1000000.0, 2) AS total_ecl_mn
FROM provisioning
GROUP BY reporting_date
ORDER BY reporting_date
"""

verified_query_library = {
    'VQ1': {
        'description': 'Sector-wise total outstanding and NPA amount breakdown across all sectors',
        'sql': sql_1
    },
    'VQ2': {
        'description': 'Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)',
        'sql': sql_2
    },
    'VQ3': {
        'description': 'IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter',
        'sql': sql_3
    },
    'VQ4': {
        'description': 'Average provision coverage ratio by sector for the latest reporting quarter',
        'sql': sql_4
    },
    'VQ5': {
        'description': 'Top 10 largest loan exposures by outstanding amount at the borrower level',
        'sql': sql_5
    },
    'VQ6': {
        'description': 'Top 5 largest exposures aggregated at the business group level',
        'sql': sql_6
    },
    'VQ7': {
        'description': 'All overdue loan accounts with their days past due and asset classification',
        'sql': sql_7
    },
    'VQ8': {
        'description': 'Distribution of loans across days-past-due buckets showing aging profile of the portfolio',
        'sql': sql_8
    },
    'VQ9': {
        'description': 'Borrowers whose internal rating was downgraded in the latest rating cycle',
        'sql': sql_9
    },
    'VQ10': {
        'description': 'Expected credit loss trend across all reporting quarters showing provisioning movement over time',
        'sql': sql_10
    }
}

# ---------------------------------------------------------------------------
# Credentials, LLMs and database (cached across Streamlit reruns)
# ---------------------------------------------------------------------------


def load_credentials():
    """Return (api_key, api_base, source). Streamlit secrets > env vars > config.json."""
    api_key, api_base, source = None, None, None

    try:
        if "OPENAI_API_KEY" in st.secrets:
            api_key = st.secrets["OPENAI_API_KEY"]
            api_base = st.secrets.get("OPENAI_API_BASE")
            source = "Streamlit secrets"
    except Exception:
        pass  # no secrets file configured

    if not api_key and os.environ.get("OPENAI_API_KEY"):
        api_key = os.environ["OPENAI_API_KEY"]
        api_base = os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")
        source = "environment variables"

    if not api_key and CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as file:
            config = json.load(file)
        api_key = config.get("OPENAI_API_KEY")
        api_base = config.get("OPENAI_API_BASE")
        source = "config.json"

    return api_key, api_base, source


@st.cache_resource(show_spinner=False)
def get_llms(api_key, api_base):
    """Set up the LLM(s) exactly as in the notebook."""
    os.environ["OPENAI_API_KEY"] = api_key
    if api_base:
        os.environ["OPENAI_BASE_URL"] = api_base
    llm_ = ChatOpenAI(model='gpt-4o-mini', temperature=0)
    evaluator_llm_ = ChatOpenAI(model='gpt-4o', temperature=0)
    return llm_, evaluator_llm_


@st.cache_resource(show_spinner=False)
def get_connection(db_path):
    """Read-only SQLite connection (URI mode with ?mode=ro blocks all writes)."""
    return sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, check_same_thread=False)


@st.cache_data(show_spinner=False)
def load_ground_truth(csv_path):
    return pd.read_csv(csv_path)


# ---------------------------------------------------------------------------
# Tool: Intent Classification
# ---------------------------------------------------------------------------
def classify_intent(user_question, query_library):
    '''
    Classifies the user question and decides which route to take.

    Returns:
    - dict: Contains 'route' (verified or generated),
                     'query_id' (template ID or None),
                     'match_reason' (short explanation of the decision).
    '''

    library_descriptions = '\n'.join(
        [f"{qid}: {entry['description']}" for qid, entry in query_library.items()]
    )

    classification_prompt = f"""

### ROLE
You are a query router for a credit risk analytics system. Your job is to decide whether a business user's question can be answered by one of the pre-approved query templates, or whether it needs fresh SQL generation.

### INPUT
User Question:
{user_question}

Available Verified Query Templates:
{library_descriptions}

### INSTRUCTIONS
1. Read the user question carefully and identify the analytical intent.
2. Compare the intent against each template description.
3. Match on semantic meaning, not exact wording. For example, 'non-performing' means NPA, 'industry' means sector, 'overdue' means days past due.
4. If a template genuinely answers the question, return that template ID.
5. If no template covers the question, return null for the query_id and set the route to generated.



### OUTPUT

Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()
    # Extract JSON from potential markdown blocks
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}


# ---------------------------------------------------------------------------
# Tool: Query Generation
# ---------------------------------------------------------------------------
def generate_query(user_question, schema_context):
    '''
    Generates a candidate SQL query for a novel question using the database schema.
    '''

    generation_prompt = f"""

### ROLE
You are a senior SQL developer specializing in credit risk analytics on a SQLite database.


{user_question}

Database Schema (single source of truth):
{schema_context}


### INSTRUCTIONS
1. Write a single SQL query that answers the user question using only the provided schema.
2. The query must be read-only. Use SELECT (or WITH ... SELECT). Never use DROP, DELETE, UPDATE, INSERT, ALTER, or TRUNCATE.
3. Use only the tables and columns listed in the schema. Do not invent columns.
4. When comparing dates, use the exact date values available in the schema notes.
5. Round monetary values to millions when appropriate.
6. Ensure the query is SQLite compatible.
7. Alias every numeric column with a suffix that states its unit, so the result is self-describing. Use _million_usd for amounts rounded to millions, _usd for amounts not rounded, _percent for percentages or ratios, _count for counts of loans or borrowers, _days for day values, _rate_percent for interest rates, and _decimal for probabilities expressed as a decimal. Avoid bare aliases like "value", "amount", or "total".

### OUTPUT
Return ONLY the SQL query, with no markdown code blocks, no comments, and no explanation.
"""

    sql = llm.invoke(generation_prompt).content.strip()
    # Strip markdown fences if present
    sql = re.sub(r'^```sql\s*|\s*```$', '', sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    sql = re.sub(r'^```\s*|\s*```$', '', sql, flags=re.MULTILINE).strip()
    return sql


# ---------------------------------------------------------------------------
# Tool: Query Validation (five checks)
# ---------------------------------------------------------------------------
def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):
    '''
    Validates a candidate SQL query through five checks before execution.

    Returns:
    - dict: Contains 'passed' (bool), 'failed_check' (str or None), 'details' (str),
            and 'relevance_confidence' (float, 0-1).
    '''

    result = {
        'passed': False,
        'failed_check': None,
        'details': '',
        'relevance_confidence': None
    }

    # Check 1: Read-only shape check
    sql_upper = candidate_sql.upper().strip()
    forbidden_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'TRUNCATE', 'REPLACE', 'ATTACH']
    if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Query must start with SELECT or WITH'
        return result
    for kw in forbidden_keywords:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            result['failed_check'] = 'read_only_shape'
            result['details'] = f'Forbidden keyword detected: {kw}'
            return result
    if ';' in candidate_sql.rstrip(';').rstrip():
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Multiple statements are not allowed'
        return result

    # Check 2: Schema conformance check
    cur = db_connection.cursor()
    real_tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    real_columns = set()
    for t in real_tables:
        for col_info in cur.execute(f"PRAGMA table_info({t})").fetchall():
            real_columns.add(col_info[1].lower())
    parsed = sqlparse.parse(candidate_sql)[0]
    tokens = [str(t).strip().lower() for t in parsed.flatten() if t.ttype is None or 'Name' in str(t.ttype)]
    referenced_identifiers = re.findall(r'\b[a-z_][a-z0-9_]*\b', candidate_sql.lower())
    sql_keywords = {'select', 'from', 'where', 'and', 'or', 'group', 'by', 'order', 'having', 'limit', 'join', 'on', 'as', 'case',
                    'when', 'then', 'else', 'end', 'sum', 'count', 'avg', 'min', 'max', 'round', 'desc', 'asc', 'left', 'right',
                    'inner', 'outer', 'distinct', 'null', 'is', 'not', 'in', 'like', 'with', 'union', 'all', 'between', 'coalesce'}
    unknown = [tok for tok in referenced_identifiers
               if tok not in sql_keywords and tok not in real_columns and tok not in real_tables
               and not tok.isdigit() and tok not in ('s', 'l', 'p', 'r', 'e6')]

    # Check 3: Parse-and-plan dry run using EXPLAIN
    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()
    except sqlite3.Error as e:
        result['failed_check'] = 'parse_plan_dry_run'
        result['details'] = f'SQL failed to parse or plan: {str(e)}'
        return result

    # Check 4: LLM relevance check
    is_verified_track = query_id is not None and query_id in query_library
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all sectors/categories/stages rather than filtering to "
        "just what the user asked). A separate response-generation step will filter and "
        "highlight the relevant rows afterward. Do NOT fail this query for lacking a "
        "WHERE clause that narrows to the user's specific sector/category/stage — judge "
        "only whether the underlying metric, tables, and aggregation logic match the "
        "question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped/filtered to answer it directly."
    )

    relevance_prompt = f"""

### ROLE
You are a senior data validator. Your job is to check whether a SQL query correctly answers a business user's question.

### CONTEXT
{track_context}

### INPUT
User Question: {user_question}

Candidate SQL:
{candidate_sql}

### INSTRUCTIONS
Assess whether the SQL genuinely answers what the user asked, considering:
1. Does it query the correct tables and columns?
2. Does it apply the right aggregations and groupings for the underlying metric?
3. Does it handle NPA correctly if asked (Substandard, Doubtful, Loss)?
4. Does it use the correct reporting or rating date if relevant?
5. If this is a verified template (see CONTEXT), do not penalize it for returning a broader result set than the question's scope — only flag it if the metric itself is wrong.

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}

"""
    relevance_response = evaluator_llm.invoke(relevance_prompt).content.strip()
    json_match = re.search(r'\{.*\}', relevance_response, re.DOTALL)
    if json_match:
        relevance_json = json.loads(json_match.group())
        result['relevance_confidence'] = relevance_json.get('confidence', 0.0)
        if relevance_json.get('verdict') == 'no' or relevance_json.get('confidence', 0.0) < 0.6:
            result['failed_check'] = 'llm_relevance'
            result['details'] = f"Relevance check failed: {relevance_json.get('reason', 'unknown')}"
            return result

    # Check 5: Verified template integrity check (verified track only)
    if query_id and query_id in query_library:
        expected_sql = query_library[query_id]['sql']
        try:
            expected_cols = [d[0] for d in cur.execute(f"{expected_sql} LIMIT 0").description]
            actual_cols = [d[0] for d in cur.execute(f"{candidate_sql} LIMIT 0").description]
            if len(expected_cols) != len(actual_cols):
                result['failed_check'] = 'template_integrity'
                result['details'] = f'Expected {len(expected_cols)} columns, got {len(actual_cols)}'
                return result
        except sqlite3.Error as e:
            result['failed_check'] = 'template_integrity'
            result['details'] = f'Template integrity check failed: {str(e)}'
            return result

    result['passed'] = True
    result['details'] = 'All validation checks passed'
    return result


# ---------------------------------------------------------------------------
# Tool: Retry Generation
# ---------------------------------------------------------------------------
def retry_generation(user_question, failed_sql, error_message, schema_context):
    '''
    Regenerates SQL after a validation failure, feeding the error back to the LLM.
    '''

    retry_prompt = f"""

### ROLE
You are a senior SQL developer fixing a query that failed validation.

### INPUT
User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

### INSTRUCTIONS
1. Fix only the specific issue identified by the validation error.
2. Preserve the original intent of the query.
3. The revised SQL must be read-only SELECT (or WITH ... SELECT).
4. Use only tables and columns from the schema.
5. Ensure the query is SQLite compatible.

### OUTPUT
Return ONLY the corrected SQL, with no markdown code blocks, no comments, and no explanation.
"""

    revised_sql = llm.invoke(retry_prompt).content.strip()
    revised_sql = re.sub(r'^```sql\s*|\s*```$', '', revised_sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    revised_sql = re.sub(r'^```\s*|\s*```$', '', revised_sql, flags=re.MULTILINE).strip()
    return revised_sql


# ---------------------------------------------------------------------------
# Tool: Query Execution
# ---------------------------------------------------------------------------
def execute_query(validated_sql, db_connection):
    '''
    Executes a gate-passed SQL query and returns the result as a DataFrame.

    Returns:
    - dict: Contains 'dataframe' (pandas DataFrame), 'reasonable' (bool),
            and 'warnings' (list of warning strings).
    '''

    result = {
        'dataframe': None,
        'reasonable': True,
        'warnings': []
    }

    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    # Reasonableness checks
    if df.empty:
        result['warnings'].append('Query returned an empty result')

    for col in df.select_dtypes(include='number').columns:
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    if len(result['warnings']) > 2:
        result['reasonable'] = False

    return result


# ---------------------------------------------------------------------------
# Tool: Response Generation
# ---------------------------------------------------------------------------
def generate_response(user_question, dataframe, route, query_id=None):
    '''
    Generates a focused natural language response from the query result.
    '''

    response_prompt = f"""

### ROLE
You are a credit risk analyst writing a concise business response for a portfolio question.

### INPUT
User Question: {user_question}

Query Result Data:
{dataframe.to_string()}

### INSTRUCTIONS
1. Answer the user's specific question directly. Do not dump the entire table.
2. If the user asked about a specific sector, stage, or category, highlight only those rows.
3. Provide context from other rows only when it adds value (for example, ranking or comparison).
4. State exact numbers from the data. Do not round beyond what is shown.
5. Flag anything notable, such as a sector close to a threshold or a strong trend.
6. Use clear, professional language suitable for a credit committee memo.
7. Keep the response focused. Two to four sentences for simple questions, up to a short paragraph for complex ones.
8. State the unit for every number, inferred from its column name: _million_usd as "$X million", _usd as "$X", _percent as "X%", _count as "X loans" or "X borrowers" depending on the entity, _days as "X days", and _decimal probabilities converted to a percentage where natural. Never state a bare number when the source column implies a unit.

### OUTPUT
Return ONLY the natural language response text, with no markdown headers or bullet points unless truly needed.
"""

    narrative = llm.invoke(response_prompt).content.strip()
    return narrative


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------
def run_pipeline(user_question, db_connection, query_library, schema_context, verbose=True):
    '''
    Runs the complete query engine pipeline for a single user question.

    The notebook printed the intermediate stages when verbose=True. In Streamlit
    those messages are collected in log['trace'] and shown in the UI instead.

    Returns:
    - dict: Complete pipeline output including narrative, SQL, data, and log.
    '''

    trace = []

    def say(message):
        if verbose:
            trace.append(message)

    log = {
        'user_question': user_question,
        'route': None,
        'query_id': None,
        'match_reason': None,
        'candidate_sql': None,
        'gate_result': None,
        'retry_used': False,
        'escalated': False,
        'executed_sql': None,
        'row_count': None,
        'confidence': None,
        'narrative': None,
        'trace': trace
    }

    # Step 1: Intent classification
    classification = classify_intent(user_question, query_library)
    log['route'] = classification['route']
    log['query_id'] = classification.get('query_id')
    log['match_reason'] = classification.get('match_reason')

    say(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
    say(f"    Reason: {log['match_reason']}")

    # Step 2: Query construction
    if log['route'] == 'verified' and log['query_id'] in query_library:
        candidate_sql = query_library[log['query_id']]['sql']
    else:
        candidate_sql = generate_query(user_question, schema_context)
    log['candidate_sql'] = candidate_sql

    say(f"[2] Query Construction: {'loaded from library' if log['route'] == 'verified' else 'generated fresh SQL'}")

    # Step 3: Validation gate
    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log['query_id'])
    log['gate_result'] = gate

    say(f"[3] Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
    if not gate['passed']:
        say(f"    Failed check: {gate.get('failed_check')}")
        say(f"    Details: {gate.get('details')}")

    # Step 4: Retry once on generated track if validation fails
    if not gate['passed'] and log['route'] == 'generated':
        say(f"    Retrying: {gate['details']}")
        candidate_sql = retry_generation(user_question, candidate_sql, gate['details'], schema_context)
        log['candidate_sql'] = candidate_sql
        log['retry_used'] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log['gate_result'] = gate

        say(f"    Retry Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
        if not gate['passed']:
            say(f"    Retry failed check: {gate.get('failed_check')}")
            say(f"    Retry details: {gate.get('details')}")

    # Step 5: Escalate if still failing
    if not gate['passed']:
        log['escalated'] = True
        log['narrative'] = f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        log['confidence'] = 'ESCALATED'
        say(f"[!] Escalated to human: {gate['details']}")
        return {'log': log, 'dataframe': None, **log}

    # Step 6: Execute
    log['executed_sql'] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result['dataframe']
    log['row_count'] = len(df)

    say(f"[4] Execute: {len(df)} rows returned")
    if exec_result['warnings']:
        say(f"    Warnings: {exec_result['warnings']}")

    # Step 7: Response generation
    narrative = generate_response(user_question, df, log['route'], log['query_id'])
    log['narrative'] = narrative

    # Confidence: carried directly from the validation gate's relevance check (0-1)
    log['confidence'] = gate.get('relevance_confidence')

    say(f"[6] Response Generation: confidence={log['confidence']}")

    return {'log': log, 'dataframe': df, **log}


# ---------------------------------------------------------------------------
# Streamlit helpers (UI layer only)
# ---------------------------------------------------------------------------
def safe_md(text):
    """Escape dollar signs so Streamlit does not render '$X ... $Y' as LaTeX."""
    return str(text).replace("$", "\\$")


def record_audit(result, source, elapsed_seconds):
    """Keep an audit record for every analytical output (session + best-effort file)."""
    log = result['log']
    record = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source': source,
        'elapsed_seconds': round(elapsed_seconds, 2),
        **{k: v for k, v in log.items() if k != 'trace'},
    }
    st.session_state.audit_log.append(record)
    try:
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass  # file system may be read-only or ephemeral; session log still holds the record
    return record


def render_result(result):
    """Display one pipeline result: answer, confidence, SQL, raw data, trace."""
    log = result['log']
    df = result['dataframe']

    if log['escalated']:
        st.warning(
            "This question could not be answered reliably and has been **escalated to a human analyst**."
        )
        st.markdown(safe_md(log['narrative']))
    else:
        st.subheader("Answer")
        st.markdown(safe_md(log['narrative']))

    # Summary metrics
    c1, c2, c3, c4 = st.columns(4)
    conf = log['confidence']
    if isinstance(conf, (int, float)):
        c1.metric("Confidence", f"{conf:.2f}")
    else:
        c1.metric("Confidence", str(conf) if conf is not None else "n/a")
    c2.metric("Route", log['route'] or "n/a")
    c3.metric("Query ID", log['query_id'] or "—")
    c4.metric("Rows returned", log['row_count'] if log['row_count'] is not None else "—")
    if isinstance(conf, (int, float)):
        st.progress(min(max(float(conf), 0.0), 1.0))

    if log.get('match_reason'):
        st.caption(f"Routing reason: {log['match_reason']}")
    if log.get('retry_used'):
        st.caption("A retry was used: the first generated SQL failed validation.")

    # SQL used
    with st.expander("SQL used", expanded=not log['escalated']):
        sql_to_show = log['executed_sql'] or log['candidate_sql']
        label = "Executed SQL" if log['executed_sql'] else "Candidate SQL (not executed)"
        st.caption(label)
        st.code(sql_to_show or "", language="sql")

    # Raw data
    if df is not None:
        with st.expander("Raw data returned", expanded=True):
            st.dataframe(df, width="stretch")
            st.download_button(
                "Download result as CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="query_result.csv",
                mime="text/csv",
            )

    # Validation gate and trace
    with st.expander("Validation gate result"):
        st.json(log['gate_result'])
    with st.expander("Pipeline trace"):
        st.code("\n".join(log.get('trace', [])), language="text")


def audit_summary_df(records):
    rows = []
    for r in records:
        gate = r.get('gate_result') or {}
        rows.append({
            'Time (UTC)': r['timestamp_utc'],
            'Source': r['source'],
            'Question': r['user_question'],
            'Route': r['route'],
            'Query ID': r['query_id'],
            'Retry': r['retry_used'],
            'Escalated': r['escalated'],
            'Gate passed': gate.get('passed'),
            'Confidence': r['confidence'],
            'Rows': r['row_count'],
            'Seconds': r['elapsed_seconds'],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# App setup: credentials, LLMs, database, test cases
# ---------------------------------------------------------------------------
st.title("🏦 Credit Risk Query Engine")
st.caption(
    "Northbridge Bank · Commercial lending portfolio · Ask a routine portfolio question in plain English. "
    "Answers come from pre-approved SQL templates or validated, read-only generated SQL, with the SQL, "
    "raw data and a confidence score shown every time."
)

if "audit_log" not in st.session_state:
    st.session_state.audit_log = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None
if "question" not in st.session_state:
    st.session_state.question = ""

api_key, api_base, cred_source = load_credentials()

setup_errors = []
if not api_key:
    setup_errors.append(
        "No OpenAI credentials found. Add `OPENAI_API_KEY` (and `OPENAI_API_BASE` if you use a custom endpoint) "
        "to Streamlit secrets, environment variables, or a local `config.json`."
    )
if not DB_PATH.exists():
    setup_errors.append(f"Database file not found: `{DB_PATH.name}` must sit next to `app.py`.")

if setup_errors:
    for msg in setup_errors:
        st.error(msg)
    st.stop()

llm, evaluator_llm = get_llms(api_key, api_base)
conn = get_connection(str(DB_PATH))

ground_truth = None
if TEST_CSV_PATH.exists():
    ground_truth = load_ground_truth(str(TEST_CSV_PATH))

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("System status")
    st.write(f"**Credentials:** {cred_source}")
    st.write("**Database:** read-only connection ✅")
    st.write(f"**Verified templates:** {len(verified_query_library)}")
    st.write(f"**Test cases loaded:** {len(ground_truth) if ground_truth is not None else 'test_queries.csv not found'}")
    st.write(f"**Answers logged this session:** {len(st.session_state.audit_log)}")

    with st.expander("Verified query library"):
        for qid, entry in verified_query_library.items():
            st.markdown(f"**{qid}**: {entry['description']}")
            st.code(entry['sql'].strip(), language="sql")

    with st.expander("Database schema given to the LLM"):
        st.code(database_schema.strip(), language="text")

    st.caption("Complex or ambiguous questions that fail validation twice are escalated to a human analyst.")

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_ask, tab_audit, tab_eval = st.tabs(["Ask a question", "Audit trail", "Evaluation"])

# ----- Ask a question ------------------------------------------------------
with tab_ask:
    def apply_example():
        choice = st.session_state.get("example_choice")
        if choice and choice != "—":
            st.session_state.question = choice

    if ground_truth is not None and 'User Query' in ground_truth.columns:
        examples = ["—"] + ground_truth['User Query'].dropna().tolist()
        st.selectbox(
            "Example questions (from the test set)",
            examples,
            key="example_choice",
            on_change=apply_example,
        )

    st.text_area(
        "Your question",
        key="question",
        height=100,
        placeholder="e.g. What is our total exposure by sector?",
    )

    run_clicked = st.button("Run query", type="primary")

    if run_clicked:
        question = st.session_state.question.strip()
        if not question:
            st.warning("Please enter a question first.")
        else:
            start = time.time()
            try:
                with st.spinner("Routing, validating and running your query..."):
                    result = run_pipeline(question, conn, verified_query_library, database_schema, verbose=True)
                record_audit(result, "interactive", time.time() - start)
                st.session_state.last_result = result
            except Exception as exc:
                st.session_state.last_result = None
                st.error(f"The pipeline hit an unexpected error: {exc}")
                st.info("This question should be passed to a human analyst.")

    if st.session_state.last_result is not None:
        render_result(st.session_state.last_result)

# ----- Audit trail ---------------------------------------------------------
with tab_audit:
    st.subheader("Audit trail")
    records = st.session_state.audit_log
    if not records:
        st.info("No answers have been generated in this session yet.")
    else:
        st.dataframe(audit_summary_df(records), width="stretch")
        a1, a2 = st.columns(2)
        a1.download_button(
            "Download full audit log (JSONL)",
            "\n".join(json.dumps(r, default=str) for r in records).encode("utf-8"),
            file_name="audit_log.jsonl",
            mime="application/jsonl",
        )
        a2.download_button(
            "Download summary (CSV)",
            audit_summary_df(records).to_csv(index=False).encode("utf-8"),
            file_name="audit_summary.csv",
            mime="text/csv",
        )
        with st.expander("Inspect a full audit record"):
            idx = st.number_input("Record number", min_value=1, max_value=len(records), value=len(records), step=1)
            st.json(records[int(idx) - 1])
    st.caption(
        "Each record holds the question, route, template ID, candidate and executed SQL, validation result, "
        "retry/escalation flags, confidence and narrative. Records are also appended to audit_log.jsonl when the "
        "host file system allows it (on Streamlit Community Cloud this file is not persistent)."
    )

# ----- Evaluation ----------------------------------------------------------
with tab_eval:
    st.subheader("Evaluation against ground truth")
    if ground_truth is None:
        st.info("`test_queries.csv` was not found next to app.py, so the evaluation is unavailable.")
    else:
        st.dataframe(ground_truth, width="stretch")
        st.caption("Runs every test case through the full pipeline (several LLM calls per case).")

        if st.button("Run evaluation on all test cases"):
            test_results = []
            progress = st.progress(0.0, text="Running test cases...")
            for i, (_, gt) in enumerate(ground_truth.iterrows()):
                start = time.time()
                try:
                    tr = run_pipeline(gt['User Query'], conn, verified_query_library, database_schema, verbose=True)
                    record_audit(tr, "evaluation", time.time() - start)
                except Exception as exc:
                    tr = {
                        'log': {}, 'dataframe': None, 'route': None, 'query_id': None,
                        'confidence': None, 'row_count': None, 'narrative': f"Pipeline error: {exc}",
                        'executed_sql': None, 'escalated': True,
                    }
                test_results.append(tr)
                progress.progress((i + 1) / len(ground_truth), text=f"Completed {i + 1} of {len(ground_truth)}")
            progress.empty()

            evaluation_rows = []
            for i, (_, gt) in enumerate(ground_truth.iterrows()):
                tr = test_results[i]
                evaluation_rows.append({
                    'Test Case': gt['Test Case'],
                    'Expected Route': gt['Expected Route'],
                    'Actual Route': tr['route'],
                    'Route Match': tr['route'] == gt['Expected Route'],
                    'Expected Query ID': gt['Expected Query ID'],
                    'Actual Query ID': tr['query_id'],
                    'Query ID Match': (
                        pd.isna(gt['Expected Query ID']) and pd.isna(tr['query_id'])
                    ) or tr['query_id'] == gt['Expected Query ID'],
                    'Confidence': tr['confidence'],
                    'Rows Returned': tr['row_count']
                })

            evaluation_df = pd.DataFrame(evaluation_rows)

            path_accuracy = evaluation_df['Route Match'].mean() * 100

            verified = evaluation_df['Expected Route'].str.strip().str.lower() == 'verified'
            query_accuracy = evaluation_df.loc[verified, 'Query ID Match'].mean() * 100

            # Escalated cases carry the string 'ESCALATED' as confidence; ignore them in the average.
            average_confidence = pd.to_numeric(evaluation_df['Confidence'], errors='coerce').mean()

            st.session_state.eval_results = {
                'df': evaluation_df,
                'path_accuracy': path_accuracy,
                'query_accuracy': query_accuracy,
                'average_confidence': average_confidence,
                'details': test_results,
            }

        ev = st.session_state.eval_results
        if ev is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Selected Path Accuracy", f"{ev['path_accuracy']:.1f}%")
            m2.metric("Selected Query Accuracy", f"{ev['query_accuracy']:.1f}%")
            m3.metric("Average Confidence Score", f"{ev['average_confidence']:.2f}")
            st.dataframe(ev['df'], width="stretch")

            st.markdown("**Per-case details**")
            for i, (_, gt) in enumerate(ground_truth.iterrows()):
                tr = ev['details'][i]
                with st.expander(f"{gt['Test Case']}: {gt['User Query']}"):
                    st.markdown(f"**Expected answer:** {safe_md(gt.get('Expected Answer', ''))}")
                    st.markdown(f"**Narrative:** {safe_md(tr.get('narrative'))}")
                    st.markdown("**Executed SQL**")
                    st.code(tr.get('executed_sql') or "", language="sql")
                    if tr.get('dataframe') is not None:
                        st.dataframe(tr['dataframe'], width="stretch")
