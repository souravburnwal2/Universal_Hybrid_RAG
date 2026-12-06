from src.tools.duckdb_tools import execute_duckdb_query
from src.tools.excel_vector_tools import search_excel_free_text
from src.tools.batch_semantic_tools import aggregate_free_text_semantics
from src.tools.chroma_tools import search_policy_handbook

# Active Tool Registry
all_tools = [
    execute_duckdb_query,
    search_excel_free_text,
    aggregate_free_text_semantics,
    search_policy_handbook
]

__all__ = [
    "all_tools",
    "execute_duckdb_query",
    "search_excel_free_text",
    "aggregate_free_text_semantics",
    "search_policy_handbook"
]
