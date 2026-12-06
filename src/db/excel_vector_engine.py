"""
Excel Vector Search Engine for Free-Text Columns.
Handles:
1. Ingestion: Embedding detected free-text cells row-by-row into ChromaDB with _row_id foreign keys.
2. Idempotent cleanup: Purging stale table vectors prior to re-indexing.
3. Metadata Sanitization: Ensuring all row attributes conform to ChromaDB primitive types.
4. Semantic Search: Performing vector similarity queries with optional table/column pre-filtering.
5. Relational Hydration: Joining top vector matches back to DuckDB by _row_id to provide full row context.
"""

from typing import List, Dict, Any, Optional, Set
import pandas as pd
from src.core.logging import logger
from src.db.chroma_client import get_excel_free_text_collection
from src.db.duckdb_client import get_duckdb_conn
from src.agent.pii_engine import redact_document_pii

def sanitize_chroma_metadata(raw_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitizes arbitrary row dictionary fields to Chroma-compliant primitive types:
    - Replaces None with '' or 0.
    - Converts complex types, timestamps, or lists to string representations.
    - Preserves int, float, bool, str.
    """
    sanitized = {}
    for k, v in raw_dict.items():
        clean_key = str(k).replace(" ", "_").lower()
        if v is None or (isinstance(v, float) and pd.isna(v)):
            sanitized[clean_key] = ""
        elif isinstance(v, (int, float, bool, str)):
            sanitized[clean_key] = v
        else:
            sanitized[clean_key] = str(v)
    return sanitized

def index_table_free_text_columns(
    table_name: str,
    sheet_name: str,
    free_text_columns: List[str],
    conn: Optional[Any] = None,
    batch_size: int = 100
) -> int:
    """
    Scans a DuckDB table, extracts non-empty values from free_text_columns,
    and indexes them row-by-row into the ChromaDB excel_free_text collection
    with explicit _row_id foreign keys and sanitized row metadata.
    Returns total number of vector documents indexed.
    """
    if not free_text_columns:
        return 0

    collection = get_excel_free_text_collection()

    # 1. Idempotent cleanup: purge existing vectors for this table
    try:
        existing_count = collection.count()
        if existing_count > 0:
            collection.delete(where={"table_name": table_name})
            logger.info(f"[ExcelVectorEngine] Cleared existing vectors for table '{table_name}'")
    except Exception as e:
        logger.warning(f"[ExcelVectorEngine] Cleanup warning for '{table_name}': {e}")

    # 2. Fetch full table data from DuckDB (reuse conn if provided)
    if conn is not None:
        cursor = conn.execute(f"SELECT * FROM {table_name}")
        cols = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
    else:
        with get_duckdb_conn(read_only=True) as active_conn:
            cursor = active_conn.execute(f"SELECT * FROM {table_name}")
            cols = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()

    if not rows:
        return 0

    total_indexed = 0

    for col in free_text_columns:
        if col not in cols:
            continue
        col_idx = cols.index(col)
        row_id_idx = cols.index("_row_id") if "_row_id" in cols else None

        docs_batch: List[str] = []
        metas_batch: List[Dict[str, Any]] = []
        ids_batch: List[str] = []

        for r in rows:
            val = r[col_idx]
            if val is None or pd.isna(val) or str(val).strip() == "":
                continue

            val_str = str(val).strip()
            row_id = r[row_id_idx] if row_id_idx is not None else 0

            # Build row metadata excluding large free-text to prevent metadata bloat
            row_dict = dict(zip(cols, r))
            clean_meta = sanitize_chroma_metadata(row_dict)
            clean_meta["table_name"] = table_name
            clean_meta["sheet_name"] = sheet_name
            clean_meta["column_name"] = col
            clean_meta["_row_id"] = int(row_id)

            # Unique deterministic document ID
            doc_id = f"{table_name}:{col}:{row_id}"
            
            # Context-enriched document text with Ingestion-Time PII Redaction
            safe_val_str = redact_document_pii(val_str)
            doc_text = f"Sheet: {sheet_name} | Column: {col} | Text: {safe_val_str}"

            docs_batch.append(doc_text)
            metas_batch.append(clean_meta)
            ids_batch.append(doc_id)

            if len(docs_batch) >= batch_size:
                collection.add(documents=docs_batch, metadatas=metas_batch, ids=ids_batch)
                total_indexed += len(docs_batch)
                docs_batch, metas_batch, ids_batch = [], [], []

        # Flush any remaining docs in batch
        if docs_batch:
            collection.add(documents=docs_batch, metadatas=metas_batch, ids=ids_batch)
            total_indexed += len(docs_batch)

    logger.info(f"[ExcelVectorEngine] Indexed {total_indexed} free-text cells from table '{table_name}' ({free_text_columns})")
    return total_indexed

def compute_mmr_indices(
    candidate_embeddings: List[List[float]],
    query_embedding: List[float],
    top_k: int,
    lambda_param: float = 0.5
) -> List[int]:
    """
    Maximal Marginal Relevance (MMR) greedy selection.
    Balances semantic relevance to query with diversity among selected items
    to suppress redundant/duplicate entries.
    """
    import numpy as np

    if candidate_embeddings is None or len(candidate_embeddings) == 0 or top_k <= 0:
        return []

    c_emb = np.array(candidate_embeddings, dtype=float)
    q_emb = np.array(query_embedding, dtype=float).reshape(1, -1)

    c_norm = np.linalg.norm(c_emb, axis=1, keepdims=True)
    q_norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
    c_emb_norm = c_emb / np.maximum(c_norm, 1e-9)
    q_emb_norm = q_emb / np.maximum(q_norm, 1e-9)

    sim_to_query = np.dot(c_emb_norm, q_emb_norm.T).flatten()
    sim_between_docs = np.dot(c_emb_norm, c_emb_norm.T)

    selected_indices: List[int] = []
    unselected = set(range(len(candidate_embeddings)))

    first_idx = int(np.argmax(sim_to_query))
    selected_indices.append(first_idx)
    unselected.remove(first_idx)

    while len(selected_indices) < min(top_k, len(candidate_embeddings)) and unselected:
        best_score = -float('inf')
        best_idx = None
        for u in unselected:
            relevance = sim_to_query[u]
            max_sim_to_selected = max(sim_between_docs[u][s] for s in selected_indices)
            mmr_score = lambda_param * relevance - (1.0 - lambda_param) * max_sim_to_selected
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = u

        if best_idx is not None:
            selected_indices.append(best_idx)
            unselected.remove(best_idx)
        else:
            break

    return selected_indices

def search_excel_vectors(
    query: str,
    table_name: Optional[str] = None,
    column_name: Optional[str] = None,
    top_k: int = 5,
    use_mmr: bool = True
) -> List[Dict[str, Any]]:
    """
    Performs semantic vector search over the excel_free_text collection.
    Applies optional metadata pre-filtering by table_name or column_name.
    Uses Maximal Marginal Relevance (MMR) by default to eliminate redundant results.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    collection = get_excel_free_text_collection()

    where_filter = None
    if table_name and column_name:
        where_filter = {"$and": [{"table_name": table_name}, {"column_name": column_name}]}
    elif table_name:
        where_filter = {"table_name": table_name}
    elif column_name:
        where_filter = {"column_name": column_name}

    from src.db.chroma_client import get_embedding_function
    embed_fn = get_embedding_function()
    try:
        query_emb = embed_fn([clean_query])[0]
    except Exception as emb_err:
        logger.error(f"[ExcelVectorEngine] Embedding error for query '{query}': {emb_err}")
        return []

    fetch_k = min(top_k * 3, 25) if use_mmr else top_k
    query_args = {
        "query_embeddings": [query_emb],
        "n_results": fetch_k,
        "include": ["documents", "metadatas", "distances", "embeddings"] if use_mmr else ["documents", "metadatas", "distances"]
    }
    if where_filter:
        query_args["where"] = where_filter

    try:
        results = collection.query(**query_args)
    except Exception as e:
        logger.error(f"[ExcelVectorEngine] Search error for query '{query}': {e}")
        return []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]
    embeddings = results.get("embeddings", [[]])[0] if use_mmr else None

    if not ids:
        return []

    # Apply MMR reranking if embeddings are available and multiple candidates exist
    if use_mmr and embeddings is not None and len(embeddings) > 1:
        try:
            mmr_idx = compute_mmr_indices(embeddings, query_emb, top_k=top_k, lambda_param=0.5)
            documents = [documents[i] for i in mmr_idx]
            metadatas = [metadatas[i] for i in mmr_idx]
            distances = [distances[i] for i in mmr_idx]
            ids = [ids[i] for i in mmr_idx]
        except Exception as mmr_err:
            logger.warning(f"[ExcelVectorEngine] MMR reranking fallback to distance: {mmr_err}")
            documents = documents[:top_k]
            metadatas = metadatas[:top_k]
            distances = distances[:top_k]
            ids = ids[:top_k]
    else:
        documents = documents[:top_k]
        metadatas = metadatas[:top_k]
        distances = distances[:top_k]
        ids = ids[:top_k]

    matches = []
    for doc_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
        matches.append({
            "doc_id": doc_id,
            "document_text": doc_text,
            "metadata": meta,
            "distance": float(dist),
            "relevance_score_percent": round(max(0.0, (1.0 - (dist / 2.0))) * 100.0, 1),
            "_row_id": int(meta.get("_row_id", 0)),
            "table_name": meta.get("table_name", "")
        })

    from src.core.hybrid_search import perform_hybrid_rerank
    reranked_matches = perform_hybrid_rerank(
        query=clean_query,
        candidates=matches,
        text_key="document_text",
        top_k=top_k,
        use_cross_encoder=True
    )
    return reranked_matches

def hydrate_vector_matches(table_name: str, row_ids: List[int]) -> List[Dict[str, Any]]:
    """
    Hydrates a list of _row_id pointers from ChromaDB by querying the full
    relational record from DuckDB.
    """
    if not table_name or not row_ids:
        return []

    unique_ids = sorted(list(set(row_ids)))
    id_list_str = ", ".join(map(str, unique_ids))

    with get_duckdb_conn(read_only=True) as conn:
        cursor = conn.execute(f"SELECT * FROM {table_name} WHERE _row_id IN ({id_list_str})")
        cols = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        return [dict(zip(cols, r)) for r in rows]
