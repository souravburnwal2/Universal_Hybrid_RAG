"""
Database Validation and Security Layer.
Enforces:
1. AST-based pre-execution security checks on dynamic SQL via sqlglot.
2. Dynamic row-capping and pagination preservation.
3. Post-retrieval data integrity assertions on SQL template outputs.
"""

from typing import List, Dict, Any, Optional, Set
import math
import sqlglot
from sqlglot import exp
from src.core.logging import logger

ALLOWED_TABLES: Set[str] = {
    "inventory",
    "product_catalog",
    "store_catalog",
    "sales_transactions",
    "business_policies",
    "business_faq",
    "rag_guide"
}

DEFAULT_LIMIT: int = 50
MAX_LIMIT: int = 150

class SecurityValidationError(Exception):
    """Raised when an ad-hoc SQL query violates security policies or AST rules."""
    pass

class DataIntegrityValidationError(Exception):
    """Raised when retrieved database rows fail schema or data integrity assertions."""
    pass

def validate_and_sanitize_sql(
    sql_query: str,
    default_limit: int = DEFAULT_LIMIT,
    max_limit: int = MAX_LIMIT,
    allowed_tables: Optional[Set[str]] = None,
    dialect: str = "sqlite"
) -> str:
    """
    Validates dynamic SQL queries using AST parsing (sqlglot).
    - Supports 'sqlite' and 'duckdb' dialects.
    - Rejects write / DDL / DML operations (DELETE, DROP, INSERT, UPDATE, ALTER, etc.).
    - Disallows multi-statement query chaining.
    - Enforces table whitelist (auto-discovers DuckDB tables when dialect='duckdb').
    - Applies dynamic row capping (preserves explicit limits <= max_limit, preserves OFFSET, injects default_limit if omitted).
    """
    clean_sql = (sql_query or "").strip()
    if not clean_sql:
        raise SecurityValidationError("SQL query string cannot be empty.")

    # 1. Parse AST with sqlglot
    try:
        parsed_statements = sqlglot.parse(clean_sql, read=dialect)
    except Exception as e:
        logger.error(f"[SecurityValidator] SQL syntax parse error ({dialect}): {e}")
        raise SecurityValidationError(f"Invalid SQL syntax ({dialect}): {e}")

    # 2. Reject multiple statements (query chaining)
    if len(parsed_statements) > 1:
        logger.warning(f"[SecurityValidator] Rejected query chaining with {len(parsed_statements)} statements.")
        raise SecurityValidationError("Multiple SQL statements / query chaining are not permitted.")

    if not parsed_statements or parsed_statements[0] is None:
        raise SecurityValidationError("Could not parse a valid SQL statement.")

    expression = parsed_statements[0]

    # 3. Whitelist statement type: Strictly SELECT or UNION of SELECTs
    if not isinstance(expression, (exp.Select, exp.Union)):
        stmt_type = type(expression).__name__
        logger.warning(f"[SecurityValidator] Forbidden statement type '{stmt_type}' in query: {clean_sql[:100]}")
        raise SecurityValidationError(
            f"Only read-only SELECT queries are permitted. Forbidden statement type: '{stmt_type}'."
        )

    # 4. Check for nested / subquery write operations
    forbidden_types = (
        exp.Insert, exp.Delete, exp.Update, exp.Drop, exp.Alter,
        exp.Create, exp.Command, exp.Pragma
    )
    for forbidden in forbidden_types:
        if expression.find(forbidden):
            logger.warning(f"[SecurityValidator] Query contains forbidden nested AST node: {forbidden.__name__}")
            raise SecurityValidationError(
                f"Prohibited mutation node detected: '{forbidden.__name__}'. Only read operations are allowed."
            )

    # 5. Table Whitelist Verification
    if allowed_tables is not None:
        active_allowed = {t.lower() for t in allowed_tables}
    elif dialect == "duckdb":
        from src.db.duckdb_client import list_duckdb_tables
        active_allowed = {t.lower() for t in list_duckdb_tables()}
    else:
        active_allowed = {t.lower() for t in ALLOWED_TABLES}

    referenced_tables = [t.name.lower() for t in expression.find_all(exp.Table) if t.name]
    for table_name in referenced_tables:
        if table_name not in active_allowed:
            logger.warning(f"[SecurityValidator] Query attempted access to unauthorized table: '{table_name}'")
            raise SecurityValidationError(
                f"Unauthorized table access: '{table_name}'. Allowed tables: {sorted(list(active_allowed))}."
            )

    # 6. Dynamic Row Capping & Pagination Preservation
    limit_node = expression.find(exp.Limit)
    if limit_node and limit_node.expression:
        try:
            raw_val = limit_node.expression.this
            requested_limit = int(str(raw_val))
            if requested_limit > max_limit:
                logger.info(f"[SecurityValidator] Clamping requested limit {requested_limit} to MAX_LIMIT {max_limit}")
                limit_node.set("expression", exp.Literal.number(max_limit))
            elif requested_limit < 1:
                limit_node.set("expression", exp.Literal.number(default_limit))
        except (ValueError, TypeError):
            limit_node.set("expression", exp.Literal.number(default_limit))
    else:
        logger.info(f"[SecurityValidator] Injected default LIMIT {default_limit} into unbounded query.")
        expression = expression.limit(default_limit)

    sanitized_sql = expression.sql(dialect=dialect)
    logger.info(f"[SecurityValidator] SQL successfully validated and sanitized ({dialect}): {sanitized_sql}")
    return sanitized_sql

def sanitize_value(key: str, val: Any) -> Any:
    """
    Sanitizes a single field value:
    - Replaces None in numeric keys or float NaN/Inf with 0.0.
    - Replaces None in non-numeric keys with 'N/A'.
    - Strips non-printable / control characters from string values.
    """
    numeric_indicators = (
        "_inr", "_price", "_cost", "_stock", "_level", "_quantity",
        "_sold", "_count", "_margin", "_percent", "_aov", "revenue", "profit"
    )
    is_numeric_key = any(ind in key.lower() for ind in numeric_indicators)

    if val is None:
        return 0.0 if is_numeric_key else "N/A"

    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return val

    if isinstance(val, str):
        # Strip non-printable / control characters (preserve standard whitespace)
        return "".join(ch for ch in val if ch.isprintable() or ch in "\n\t ")

    return val

def sanitize_row_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitizes all fields within a single database row dictionary."""
    return {k: sanitize_value(k, v) for k, v in row.items()}

def sanitize_rows_payload(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sanitizes a list of database row dictionaries."""
    return [sanitize_row_payload(r) for r in rows]

def validate_and_sanitize_dynamic_result(
    rows: List[Dict[str, Any]],
    max_chars: int = 12000
) -> str:
    """
    Post-retrieval validation and sanitization for ad-hoc dynamic queries (execute_sql_query).
    - Translates 0 rows into explicit semantic confirmation.
    - Cleans None and NaN across all dynamic columns.
    - Enforces character/token budget ceiling to prevent LLM context explosion.
    """
    if not rows:
        return "Query executed successfully with 0 matching records."

    sanitized = sanitize_rows_payload(rows)
    col_names = list(sanitized[0].keys())

    lines = []
    current_len = 0
    truncated = False
    for idx, r in enumerate(sanitized):
        row_str = str(r)
        if current_len + len(row_str) > max_chars:
            lines.append(f"... [{len(sanitized) - idx} additional rows truncated to preserve context budget]")
            truncated = True
            break
        lines.append(row_str)
        current_len += len(row_str)

    header = f"Columns: {col_names}\nRows ({len(lines) if not truncated else idx} shown of {len(sanitized)} total):\n"
    return header + "\n".join(lines)

def validate_retrieved_rows(
    rows: List[Dict[str, Any]],
    template_name: str,
    required_keys: Optional[List[str]] = None,
    non_negative_keys: Optional[List[str]] = None,
    max_rows: int = 150
) -> List[Dict[str, Any]]:
    """
    Post-retrieval data integrity validation for SQL template outputs.
    - Validates expected schema keys.
    - Asserts non-negative values for monetary / inventory metrics.
    - Enforces row ceiling to prevent context explosion.
    - Sanitizes None / NaN pollution on all row fields.
    - Raises DataIntegrityValidationError if data corruption is detected.
    """
    if not isinstance(rows, list):
        raise DataIntegrityValidationError(f"[{template_name}] Expected list of rows, got {type(rows).__name__}")

    if not rows:
        return rows

    # Row ceiling guardrail
    if len(rows) > max_rows:
        logger.warning(f"[{template_name}] Row count ({len(rows)}) exceeded max ceiling ({max_rows}). Truncating.")
        rows = rows[:max_rows]

    sanitized_rows = []
    # Validate each row against required keys and non-negative constraints
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise DataIntegrityValidationError(f"[{template_name}] Row {idx} is not a valid dictionary: {row}")

        if required_keys:
            for key in required_keys:
                if key not in row or row[key] is None:
                    err_msg = f"[{template_name}] Integrity error: Missing or null required field '{key}' in row {idx}."
                    logger.error(err_msg)
                    raise DataIntegrityValidationError(err_msg)

        if non_negative_keys:
            for key in non_negative_keys:
                val = row.get(key)
                if val is not None:
                    try:
                        num_val = float(val)
                    except (ValueError, TypeError):
                        num_val = None

                    if num_val is not None and num_val < 0:
                        err_msg = f"[{template_name}] Integrity error: Field '{key}' has negative value {num_val} in row {idx}."
                        logger.error(err_msg)
                        raise DataIntegrityValidationError(err_msg)

        sanitized_rows.append(sanitize_row_payload(row))

    return sanitized_rows
