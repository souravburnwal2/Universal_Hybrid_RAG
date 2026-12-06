from pathlib import Path
from typing import List, Dict, Any

from src.config import settings
from src.core.logging import logger
from src.db.chroma_client import is_chroma_ready
from src.db.duckdb_client import is_duckdb_catalog_ready
from src.db.excel_engine import ingest_arbitrary_excel_to_duckdb
from src.db.pdf_engine import ingest_arbitrary_pdf

def ingest_all_excel_files_to_duckdb() -> List[Dict[str, Any]]:
    """
    Scans settings.DATA_DIR for all Excel files (.xlsx, .xls)
    and dynamically ingests each file into DuckDB & ChromaDB free-text index.
    """
    data_dir = Path(settings.DATA_DIR)
    excel_files = list(data_dir.glob("*.xlsx")) + list(data_dir.glob("*.xls"))
    if not excel_files:
        logger.warning(f"No Excel files found in {data_dir} to ingest.")
        return []

    logger.info(f"Auto-discovered {len(excel_files)} Excel file(s) in {data_dir}: {[f.name for f in excel_files]}")
    all_summaries = []
    for file_path in excel_files:
        try:
            summaries = ingest_arbitrary_excel_to_duckdb(file_path)
            all_summaries.extend(summaries)
        except Exception as e:
            logger.error(f"Failed to ingest Excel file {file_path.name}: {e}", exc_info=True)
    return all_summaries

def ingest_all_pdf_files() -> List[Dict[str, Any]]:
    """
    Scans settings.DATA_DIR for all *.pdf files and ingests each
    using the universal structure-aware PDF engine.
    """
    data_dir = Path(settings.DATA_DIR)
    pdf_files = list(data_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {data_dir} to ingest.")
        return []

    logger.info(f"Auto-discovered {len(pdf_files)} PDF file(s) in {data_dir}: {[f.name for f in pdf_files]}")
    results = []
    for pdf_path in pdf_files:
        try:
            res = ingest_arbitrary_pdf(pdf_path)
            results.append(res)
        except Exception as e:
            logger.error(f"Failed to ingest PDF file {pdf_path.name}: {e}", exc_info=True)
    return results

def ensure_data_ready(force_reindex: bool = False) -> None:
    """Ensures DuckDB and ChromaDB exist and are populated."""
    duckdb_ok = is_duckdb_catalog_ready()
    chroma_ok = is_chroma_ready()

    if force_reindex or not duckdb_ok or not chroma_ok:
        logger.info("Initializing & indexing databases...")
        if force_reindex or not duckdb_ok:
            ingest_all_excel_files_to_duckdb()
        if force_reindex or not chroma_ok:
            ingest_all_pdf_files()
        logger.info("All datastores indexed and ready.")
    else:
        logger.info("Datastores already indexed and ready. Skipping ingestion.")
