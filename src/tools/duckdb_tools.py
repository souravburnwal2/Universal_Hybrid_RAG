"""
DuckDB Dynamic SQL Tool for Arbitrary Excel Analysis.
Enforces:
1. AST validation via sqlglot for DuckDB dialect (SELECT-only, table whitelist).
2. Runtime security pragmas: SET enable_external_access = false, SET max_memory = '512MB'.
3. Query timeout protection via threading.Timer watchdog calling conn.interrupt().
4. Read-only query execution against analytics.duckdb.
5. Dynamic row capping (default 50, max 150) and pagination preservation.
6. None/NaN sanitization and character budget ceilings (max 12,000 chars).
"""

import re
import threading
from typing import Optional, List, Dict, Any
from langchain_core.tools import tool

from src.db.duckdb_client import get_duckdb_conn, list_duckdb_tables
from src.db.validation import (
    validate_and_sanitize_sql,
    validate_and_sanitize_dynamic_result,
    SecurityValidationError
)
from src.core.logging import logger, log_retrieval

QUERY_TIMEOUT_SECONDS: float = 3.0

@tool
def execute_duckdb_query(sql_query: str) -> str:
    """Execute read-only SQL queries on DuckDB across ingested Excel tables for calculations, aggregations (SUM, AVG, COUNT), filtering, and sorting.

    Args:
        sql_query: Read-only SELECT query matching schema tables/columns. Push down all math and aggregates into SQL.
    """
    clean_query = (sql_query or "").strip()
    if not clean_query:
        return "Error: SQL query string cannot be empty."

    try:
        # 1. Pre-execution AST validation & dynamic row-capping for DuckDB
        sanitized_query = validate_and_sanitize_sql(clean_query, dialect="duckdb")

        # 2. Execute using physical read-only DuckDB connection with runtime security & timeout watchdog
        with get_duckdb_conn(read_only=True) as conn:
            # Enforce tool-level execution constraints
            conn.execute("SET enable_external_access = false;")
            conn.execute("SET max_memory = '512MB';")

            # 3. Watchdog timer to kill runaway queries/Cartesian products
            timer = threading.Timer(QUERY_TIMEOUT_SECONDS, conn.interrupt)
            timer.start()
            try:
                cursor = conn.execute(sanitized_query)
                col_names = [desc[0] for desc in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
            except Exception as q_err:
                err_msg = str(q_err)
                if "interrupt" in err_msg.lower():
                    logger.error(f"[DuckDBTool] Query timeout exceeded ({QUERY_TIMEOUT_SECONDS}s): {sanitized_query}")
                    return f"Execution Timeout Error: Query exceeded {QUERY_TIMEOUT_SECONDS}-second safety limit."
                
                # Self-healing retry for ambiguous column references in joins
                # e.g. Binder Error: Ambiguous reference to column name "store_name" (use: 't1.col' or 't2.col')
                if "Ambiguous reference to column name" in err_msg and "use: '" in err_msg:
                    match_col = re.search(r'Ambiguous reference to column name "([^"]+)"', err_msg)
                    match_use = re.search(r"use: '([^']+)'", err_msg)
                    if match_col and match_use:
                        bad_col = match_col.group(1)
                        good_col = match_use.group(1)
                        healed_query = re.sub(rf'\b{re.escape(bad_col)}\b', good_col, sanitized_query)
                        logger.info(f"[DuckDBTool] Self-healing ambiguous column '{bad_col}' -> '{good_col}'")
                        try:
                            cursor = conn.execute(healed_query)
                            col_names = [desc[0] for desc in cursor.description] if cursor.description else []
                            rows = cursor.fetchall()
                            sanitized_query = healed_query
                        except Exception as retry_err:
                            raise retry_err
                    else:
                        raise q_err
                else:
                    raise q_err
            finally:
                timer.cancel()

            # 4. Format rows as dictionaries
            formatted_rows: List[Dict[str, Any]] = [dict(zip(col_names, row)) for row in rows]
            log_retrieval(source="duckdb:custom_sql", query=sanitized_query, retrieved_data=formatted_rows)
            
            # 5. Sanitize values (NaN/None) and enforce character budget ceiling
            return validate_and_sanitize_dynamic_result(formatted_rows)

    except SecurityValidationError as se:
        logger.warning(f"[DuckDBTool] Security rejection: {se}")
        return f"Security Validation Error: {se}"
    except Exception as e:
        logger.error(f"[DuckDBTool] SQL execution error for '{sql_query}': {e}")
        return f"SQL Execution Error: {e}"
