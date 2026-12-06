"""
Vector Search Tool for Free-Text Excel Columns.
Part of the Hybrid Search Engine for Arbitrary Tabular Datasets.
Executes semantic similarity search over ChromaDB and automatically hydrates
matching records from DuckDB using _row_id foreign keys.
"""

from typing import Optional, List, Dict, Any
from langchain_core.tools import tool
from src.core.logging import logger, log_retrieval
from src.db.excel_vector_engine import search_excel_vectors, hydrate_vector_matches
from src.db.validation import validate_and_sanitize_dynamic_result

@tool
def search_excel_free_text(
    query: str,
    table_name: Optional[str] = None,
    column_name: Optional[str] = None,
    k: int = 5
) -> str:
    """Semantic vector search over free-text Excel columns using MMR to discover diverse qualitative themes, reasons, and representative quotes.

    Args:
        query: Search phrase for qualitative discovery (e.g., 'complaint reasons', 'refund rules').
        table_name: Optional table name to filter search (format: filename_sheetname).
        column_name: Optional free-text column name to search.
        k: Number of diverse matching records to return (default: 5).
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return "Error: Search query cannot be empty."

    logger.info(f"[ExcelVectorTool] Searching for '{clean_query}' (table={table_name}, column={column_name}, k={k})")

    matches = search_excel_vectors(
        query=clean_query,
        table_name=table_name,
        column_name=column_name,
        top_k=k
    )

    if not matches:
        return f"No matching free-text records found for query: '{clean_query}'."

    # Group row IDs by table for hydration
    table_to_rows: Dict[str, List[int]] = {}
    row_to_score: Dict[int, float] = {}
    for m in matches:
        t = m["table_name"]
        rid = m["_row_id"]
        table_to_rows.setdefault(t, []).append(rid)
        row_to_score[rid] = m["relevance_score_percent"]

    # Hydrate records from DuckDB
    hydrated_results: List[Dict[str, Any]] = []
    for t_name, r_ids in table_to_rows.items():
        records = hydrate_vector_matches(t_name, r_ids)
        for rec in records:
            rec["_relevance_score"] = f"{row_to_score.get(rec.get('_row_id', 0), 0.0)}%"
            hydrated_results.append(rec)

    log_retrieval(
        source="chromadb:excel_free_text",
        query=clean_query,
        retrieved_data=hydrated_results,
        metadata={"table_name": table_name, "column_name": column_name, "k": k}
    )

    # Sanitize and format into bounded LLM result
    header = f"--- SEMANTIC MATCHES FOUND ({len(hydrated_results)} records hydrated from DuckDB) ---\n"
    formatted = validate_and_sanitize_dynamic_result(hydrated_results)
    return header + formatted
