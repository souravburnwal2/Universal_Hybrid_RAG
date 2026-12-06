from typing import Optional
from langchain_core.tools import tool
from src.config import settings
from src.db.chroma_client import get_handbook_collection
from src.core.logging import logger, log_retrieval
from src.core.hybrid_search import perform_hybrid_rerank

@tool
def search_policy_handbook(
    query: str,
    document_name: Optional[str] = None,
    page_number: Optional[int] = None,
    n_results: int = 3,
    max_distance_threshold: Optional[float] = None
) -> str:
    """
    Search retail policies, employee handbooks, vendor agreements, compliance guidelines,
    refund rules, or operational SOPs in ChromaDB using hybrid dense+BM25 search with cross-encoder reranking.
    Optionally filter by document_name (e.g. 'retail_business_handbook.pdf') or page_number.
    """
    threshold = max_distance_threshold or settings.MAX_DISTANCE_THRESHOLD
    collection = get_handbook_collection()

    # Retrieve candidate pool for hybrid ranker (e.g. top 10 candidates)
    fetch_k = max(n_results * 3, 10)
    query_kwargs = {
        "query_texts": [query],
        "n_results": fetch_k,
        "include": ["documents", "metadatas", "distances"]
    }

    where_filters = {}
    if document_name:
        where_filters["source_file"] = document_name
    if page_number is not None:
        where_filters["page_number"] = page_number

    if len(where_filters) == 1:
        query_kwargs["where"] = where_filters
    elif len(where_filters) > 1:
        query_kwargs["where"] = {"$and": [{k: v} for k, v in where_filters.items()]}

    try:
        results = collection.query(**query_kwargs)
    except Exception as e:
        logger.error(f"ChromaDB search error: {e}")
        return f"ChromaDB error: {e}"

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    raw_candidates = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        raw_candidates.append({
            "document_text": doc,
            "metadata": meta,
            "distance": float(dist),
            "relevance_score_percent": round(max(0, (1 - (dist / 2))) * 100, 1)
        })

    # Apply Hybrid RRF (Dense + BM25) and FlashRank cross-encoder reranking
    retrieval_records = perform_hybrid_rerank(
        query=query,
        candidates=raw_candidates,
        text_key="document_text",
        top_k=n_results,
        use_cross_encoder=True
    )

    log_retrieval(
        source="chromadb:handbook",
        query=query,
        retrieved_data=retrieval_records,
        metadata={"filter_doc": document_name, "filter_page_number": page_number, "n_results": n_results}
    )

    if not documents:
        filter_str = f" in '{document_name}'" if document_name else ""
        return f"No handbook policies found matching query: '{query}'{filter_str}."

    formatted_docs = []
    for item in retrieval_records:
        if item["distance"] > threshold:
            continue

        meta = item["metadata"] or {}
        chunk_name = meta.get("chunk_name", f"p{meta.get('page_number', 'unknown')}")
        src = meta.get("source_file", "handbook")
        page = meta.get("page_number", "Unknown")
        c_type = meta.get("chunk_type", "text")
        badge = " [TABLE]" if c_type == "table" else (" [SCANNED OCR]" if c_type == "ocr" else "")
        formatted_docs.append(
            f"[{src} - Page {page}{badge} | {chunk_name}]:\n{item['document_text'].strip()}"
        )

    if not formatted_docs:
        filter_str = f" in '{document_name}'" if document_name else ""
        return f"No sufficiently relevant handbook policies found for '{query}'{filter_str} (all matches exceeded distance threshold {threshold})."

    return "\n\n---\n\n".join(formatted_docs)

