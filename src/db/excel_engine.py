"""
Universal Arbitrary Excel Ingestion & Profiling Engine for DuckDB.
Handles:
1. Dynamic table creation in format: filename_sheetname.
2. Smart pre-filtering: skip empty rows/columns, title banners, manage multi-level headers.
3. Automated column sanitization & type inference with _row_id primary key.
4. Deep DuckDB-powered table summarization (SUMMARIZE, ranges, distinct samples, free-text detection).
5. Generation and persistent storage of LLM prompt-ready table summaries.
"""

import re
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import duckdb

from src.config import settings
from src.core.logging import logger
from src.db.duckdb_client import get_duckdb_conn

def sanitize_identifier(raw_name: str) -> str:
    """Sanitizes file or sheet name to a valid SQL table or column identifier."""
    clean = re.sub(r'[^a-zA-Z0-9_]', '_', str(raw_name).strip()).lower()
    clean = re.sub(r'_+', '_', clean).strip('_')
    if not clean:
        clean = "col"
    if clean[0].isdigit():
        clean = f"t_{clean}"
    return clean

def coerce_dirty_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects string/object columns containing formatted currencies (₹, $, €, £),
    commas (e.g. 1,000), or percentages (e.g. 15%) and converts them to numeric floats.
    Ensures DuckDB arithmetic aggregations (SUM, AVG, MIN, MAX) work automatically.
    """
    currency_pattern = re.compile(r'^[\$₹€£]?\s*[-+]?[0-9]{1,3}(,[0-9]{3})*(\.[0-9]+)?%?$')
    for col in df.columns:
        if col == "_row_id":
            continue
        if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            non_nulls = df[col].dropna().astype(str).str.strip()
            if len(non_nulls) == 0:
                continue
            sample = non_nulls.head(50)
            matches = sample.apply(lambda v: bool(currency_pattern.match(v)))
            if matches.mean() >= 0.8:
                try:
                    cleaned = df[col].astype(str).str.replace(r'[\$₹€£,\s]', '', regex=True)
                    has_pct = cleaned.str.endswith('%')
                    cleaned = cleaned.str.rstrip('%')
                    numeric_series = pd.to_numeric(cleaned, errors='coerce')
                    numeric_series = numeric_series.where(~has_pct, numeric_series / 100.0)
                    df[col] = numeric_series
                    logger.info(f"[ExcelEngine] Auto-coerced formatted column '{col}' to numeric float.")
                except Exception as e:
                    logger.warning(f"[ExcelEngine] Could not coerce column '{col}': {e}")
    return df

def detect_and_clean_headers(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Detects true header row, skips title banners/empty rows,
    handles multi-level headers, and cleans column names.
    """
    # 1. Drop completely empty rows and columns
    df = df_raw.dropna(how="all").dropna(how="all", axis=1).reset_index(drop=True)
    if df.empty:
        return df

    # 2. Check if row 0 is a sparse title banner (e.g. only 1 non-null value while df has > 1 cols)
    header_idx = 0
    max_scan_rows = min(5, len(df))
    for r in range(max_scan_rows):
        non_null_count = df.iloc[r].notna().sum()
        total_cols = df.shape[1]
        # If this row has high non-null density (> 50% of columns) and mostly strings, it's likely the header
        if total_cols > 1 and non_null_count > 1 and (non_null_count / total_cols) >= 0.5:
            header_idx = r
            break

    # If header is not at row 0, promote that row to header and discard banner rows
    if header_idx > 0:
        logger.info(f"[ExcelEngine] Skipped {header_idx} title/banner rows. Using row {header_idx} as header.")
        df.columns = df.iloc[header_idx]
        df = df.iloc[header_idx + 1:].reset_index(drop=True)
    elif isinstance(df.columns, pd.MultiIndex):
        # Flatten MultiIndex columns if present
        flattened = []
        for col_tuple in df.columns:
            clean_parts = [str(p).strip() for p in col_tuple if p and not str(p).startswith("Unnamed")]
            flattened.append("_".join(clean_parts) if clean_parts else "col")
        df.columns = flattened

    # 3. Drop any rows that are entirely empty after header promotion
    df = df.dropna(how="all").reset_index(drop=True)

    # 4. Sanitize and deduplicate column names
    seen_cols = {}
    clean_cols = []
    for idx, col in enumerate(df.columns):
        base_name = sanitize_identifier(str(col)) if col is not None else f"col_{idx+1}"
        if base_name in seen_cols:
            seen_cols[base_name] += 1
            clean_cols.append(f"{base_name}_{seen_cols[base_name]}")
        else:
            seen_cols[base_name] = 1
            clean_cols.append(base_name)

    df.columns = clean_cols

    # 5. Add internal sequential primary key _row_id
    if "_row_id" not in df.columns:
        df.insert(0, "_row_id", range(1, len(df) + 1))

    return df

def generate_duckdb_table_summary(conn: duckdb.DuckDBPyConnection, table_name: str, source_file: str, sheet_name: str) -> Dict[str, Any]:
    """
    Uses DuckDB's native SUMMARIZE command and statistical sampling to produce:
    1. A complete JSON schema metadata dictionary.
    2. A compact, prompt-ready markdown block for the LLM system prompt.
    """
    # 1. Total row count
    row_count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]

    # 2. Native DuckDB SUMMARIZE
    summary_df = conn.execute(f"SUMMARIZE {table_name}").df()

    columns_meta = {}
    prompt_lines = [
        f"Table: {table_name} (Source: {source_file} -> Sheet: '{sheet_name}', Total Rows: {row_count})"
    ]

    for _, row in summary_df.iterrows():
        col_name = str(row["column_name"])
        col_type = str(row["column_type"])
        null_pct = round(float(row["null_percentage"]), 1) if pd.notna(row["null_percentage"]) else 0.0

        if col_name == "_row_id":
            continue

        raw_avg = row["avg"]
        parsed_avg = None
        if pd.notna(raw_avg):
            try:
                parsed_avg = round(float(raw_avg), 2)
            except (ValueError, TypeError):
                parsed_avg = str(raw_avg)

        raw_unique = row["approx_unique"]
        parsed_unique = None
        if pd.notna(raw_unique):
            try:
                parsed_unique = int(raw_unique)
            except (ValueError, TypeError):
                parsed_unique = None

        meta: Dict[str, Any] = {
            "type": col_type,
            "null_percentage": null_pct,
            "min": row["min"] if pd.notna(row["min"]) else None,
            "max": row["max"] if pd.notna(row["max"]) else None,
            "avg": parsed_avg,
            "approx_unique": parsed_unique,
            "sample_values": [],
            "is_free_text": False
        }

        # Check for free text or categorical samples
        if "VARCHAR" in col_type.upper() or "TEXT" in col_type.upper():
            try:
                # Sample distinct non-null values
                samples_query = f"""
                    SELECT DISTINCT {col_name} 
                    FROM {table_name} 
                    WHERE {col_name} IS NOT NULL AND {col_name} != '' 
                    LIMIT 4
                """
                samples = [str(s[0]) for s in conn.execute(samples_query).fetchall()]
                meta["sample_values"] = samples

                # Check if it's free-text (average character length > 35)
                avg_len_query = f"SELECT AVG(LENGTH({col_name})) FROM {table_name} WHERE {col_name} IS NOT NULL"
                avg_len = conn.execute(avg_len_query).fetchone()[0]
                if avg_len and avg_len > 35:
                    meta["is_free_text"] = True
            except Exception as e:
                logger.warning(f"[ExcelEngine] Could not sample column {col_name}: {e}")

        columns_meta[col_name] = meta

        # Build prompt-friendly line
        details = []
        if meta["is_free_text"]:
            details.append("SEMANTIC FREE-TEXT -> Indexed in Vector DB for semantic search")
        elif meta["sample_values"]:
            sample_str = ", ".join([f"'{s}'" for s in meta["sample_values"][:3]])
            details.append(f"Examples: [{sample_str}]")
        elif meta["min"] is not None and meta["max"] is not None:
            details.append(f"Range: {meta['min']} to {meta['max']}")
            if meta["avg"] is not None:
                details.append(f"Avg: {meta['avg']}")

        if null_pct > 0:
            details.append(f"{null_pct}% null")

        detail_str = f" ({'; '.join(details)})" if details else ""
        prompt_lines.append(f"  - {col_name} [{col_type}]{detail_str}")

    prompt_summary = "\n".join(prompt_lines)

    return {
        "table_name": table_name,
        "source_file": source_file,
        "sheet_name": sheet_name,
        "row_count": row_count,
        "column_count": len(columns_meta),
        "columns": columns_meta,
        "prompt_summary": prompt_summary
    }

def init_table_catalog(conn: duckdb.DuckDBPyConnection) -> None:
    """Initializes the persistent metadata catalog table in DuckDB."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS _table_catalog (
            table_name VARCHAR PRIMARY KEY,
            source_file VARCHAR,
            sheet_name VARCHAR,
            row_count BIGINT,
            column_count INTEGER,
            schema_json TEXT,
            prompt_summary TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

def ingest_arbitrary_excel_to_duckdb(file_path: Path | str) -> List[Dict[str, Any]]:
    """
    Ingests all sheets from an arbitrary Excel file into DuckDB.
    - Table naming convention: filename_sheetname.
    - Pre-filtering: skips empty rows, cleans multi-headers, sanitizes columns.
    - Computes DuckDB statistics & summary.
    - Saves metadata to _table_catalog in DuckDB.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found at: {path}")

    filename_stem = sanitize_identifier(path.stem)

    # Use high-performance Rust-based calamine engine for 5x-10x faster parsing and 70% lower RAM
    try:
        excel_file = pd.ExcelFile(str(path), engine="calamine")
        active_engine = "calamine (Rust)"
    except Exception as e:
        logger.warning(f"[ExcelEngine] Calamine parser unavailable ({e}). Falling back to openpyxl.")
        excel_file = pd.ExcelFile(str(path))
        active_engine = "openpyxl (fallback)"

    logger.info(f"[ExcelEngine] Ingesting arbitrary Excel: {path.name} (prefix: '{filename_stem}', engine: {active_engine})")
    ingested_summaries = []

    try:
        with get_duckdb_conn(read_only=False) as conn:
            init_table_catalog(conn)

            for sheet in excel_file.sheet_names:
                sheet_clean = sanitize_identifier(sheet)
                table_name = f"{filename_stem}_{sheet_clean}"

                try:
                    # Read raw sheet
                    df_raw = pd.read_excel(excel_file, sheet_name=sheet)
                    # Pre-filter and clean headers
                    df_clean = detect_and_clean_headers(df_raw)
                    # Auto-coerce currency/percentage strings to clean numeric floats
                    df_clean = coerce_dirty_numeric_columns(df_clean)

                    if df_clean.empty:
                        logger.warning(f"[ExcelEngine] Sheet '{sheet}' is empty after cleaning. Skipping.")
                        continue

                    # Load into DuckDB using register & CREATE OR REPLACE
                    conn.register("temp_df", df_clean)
                    conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM temp_df")
                    conn.unregister("temp_df")

                    logger.info(f"[ExcelEngine] Ingested sheet '{sheet}' -> Table '{table_name}' ({len(df_clean)} rows)")

                    # Generate comprehensive DuckDB table summary
                    summary = generate_duckdb_table_summary(
                        conn=conn,
                        table_name=table_name,
                        source_file=path.name,
                        sheet_name=sheet
                    )

                    # Store into persistent _table_catalog
                    conn.execute("""
                        INSERT OR REPLACE INTO _table_catalog 
                        (table_name, source_file, sheet_name, row_count, column_count, schema_json, prompt_summary)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        table_name,
                        path.name,
                        sheet,
                        summary["row_count"],
                        summary["column_count"],
                        json.dumps(summary["columns"]),
                        summary["prompt_summary"]
                    ))

                    # Synchronize any detected free-text columns to ChromaDB Vector Store & DuckDB BM25 FTS
                    free_text_cols = [k for k, v in summary["columns"].items() if v.get("is_free_text")]
                    if free_text_cols:
                        from src.db.excel_vector_engine import index_table_free_text_columns
                        index_table_free_text_columns(
                            table_name=table_name,
                            sheet_name=sheet,
                            free_text_columns=free_text_cols,
                            conn=conn
                        )
                        try:
                            cols_args = ", ".join([f"'{c}'" for c in free_text_cols])
                            conn.execute(f"PRAGMA create_fts_index('{table_name}', '_row_id', {cols_args});")
                            logger.info(f"[ExcelEngine] Created DuckDB FTS BM25 index on '{table_name}' for columns {free_text_cols}")
                        except Exception as fts_err:
                            logger.warning(f"[ExcelEngine] Could not create FTS index on '{table_name}': {fts_err}")

                    ingested_summaries.append(summary)

                except Exception as e:
                    logger.error(f"[ExcelEngine] Error processing sheet '{sheet}': {e}", exc_info=True)
                    raise
    finally:
        excel_file.close()

    logger.info(f"[ExcelEngine] Successfully ingested {len(ingested_summaries)} sheet(s) from {path.name} into DuckDB.")
    return ingested_summaries

def get_all_table_summaries() -> List[Dict[str, Any]]:
    """Retrieves all registered table schemas from DuckDB _table_catalog."""
    if not settings.DUCKDB_PATH.exists():
        return []
    with get_duckdb_conn(read_only=True) as conn:
        rows = conn.execute("""
            SELECT table_name, source_file, sheet_name, row_count, column_count, schema_json, prompt_summary
            FROM _table_catalog
            ORDER BY table_name ASC
        """).fetchall()

        results = []
        for r in rows:
            results.append({
                "table_name": r[0],
                "source_file": r[1],
                "sheet_name": r[2],
                "row_count": r[3],
                "column_count": r[4],
                "columns": json.loads(r[5]),
                "prompt_summary": r[6]
            })
        return results

def get_system_prompt_schema_context(table_names: Optional[List[str]] = None) -> str:
    """
    Returns a clean, compact markdown block of all relevant table summaries
    specifically designed to be dropped directly into the LLM system prompt.
    """
    summaries = get_all_table_summaries()
    if not summaries:
        return "No database tables currently registered."

    selected = [s for s in summaries if not table_names or s["table_name"] in table_names]
    if not selected:
        return "No matching database tables found."

    blocks = ["DATABASE SCHEMA CONTEXT (DuckDB Tables Available):"]
    for s in selected:
        blocks.append(s["prompt_summary"])

    return "\n\n".join(blocks)

