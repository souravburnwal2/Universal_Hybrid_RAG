"""
Cross-Encoder Reranker using FlashRank (Ultra-lightweight ONNX CPU runtime).
Reranks retrieved candidate passages by computing query-passage cross-attention,
filtering out irrelevant context and boosting answer precision.
"""

from typing import List, Dict, Any, Optional
from src.core.logging import logger

_ranker_instance = None

def get_ranker():
    """Returns singleton FlashRank Ranker instance."""
    global _ranker_instance
    if _ranker_instance is None:
        try:
            from flashrank import Ranker
            _ranker_instance = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
            logger.info("[Reranker] Initialized FlashRank ms-marco-TinyBERT-L-2-v2 engine.")
        except Exception as e:
            logger.warning(f"[Reranker] Could not initialize FlashRank: {e}. Fallback to passthrough.")
            _ranker_instance = False
    return _ranker_instance

def rerank_passages(
    query: str,
    passages: List[Dict[str, Any]],
    text_key: str = "text",
    top_k: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Reranks a list of passage dictionaries based on relevance to query.
    
    Args:
        query: User search query.
        passages: List of dicts, each containing text under text_key.
        text_key: Dict key containing passage text.
        top_k: Optional maximum number of reranked passages to return.
    
    Returns:
        Sorted list of passages with 'rerank_score' attached.
    """
    if not passages or len(passages) <= 1:
        return passages[:top_k] if top_k else passages

    ranker = get_ranker()
    if not ranker:
        return passages[:top_k] if top_k else passages

    try:
        from flashrank import RerankRequest

        formatted_passages = [
            {"id": idx, "text": p.get(text_key, "")}
            for idx, p in enumerate(passages)
        ]

        rerank_req = RerankRequest(query=query, passages=formatted_passages)
        ranked_results = ranker.rerank(rerank_req)

        reranked_output: List[Dict[str, Any]] = []
        for r in ranked_results:
            orig_idx = r["id"]
            passage_copy = dict(passages[orig_idx])
            passage_copy["rerank_score"] = float(r.get("score", 0.0))
            reranked_output.append(passage_copy)

        if top_k is not None:
            reranked_output = reranked_output[:top_k]

        logger.info(f"[Reranker] Reranked {len(passages)} candidates down to {len(reranked_output)} (top score: {reranked_output[0].get('rerank_score', 0.0):.4f})")
        return reranked_output

    except Exception as e:
        logger.warning(f"[Reranker] Error during reranking: {e}. Returning original candidates.")
        return passages[:top_k] if top_k else passages
