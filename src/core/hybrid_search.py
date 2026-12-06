"""
Hybrid Search Engine (Dense Embeddings + BM25 Lexical + RRF + Cross-Encoder Reranking).
Combines:
1. Dense Vector Embeddings (Semantic Recall)
2. BM25 Lexical Matching (Exact Keyword, SKU, and Number Precision)
3. Reciprocal Rank Fusion (RRF) for Rank Merging
4. FlashRank Cross-Encoder for Final Context Pruning
"""

import re
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from src.core.logging import logger
from src.core.reranker import rerank_passages

def tokenize_for_bm25(text: str) -> List[str]:
    """Simple alphanumeric tokenizer for BM25 matching."""
    return re.findall(r'[a-zA-Z0-9_\-]+', text.lower())

def reciprocal_rank_fusion(
    ranked_lists: List[List[Any]],
    c: int = 60
) -> Dict[Any, float]:
    """
    Computes Reciprocal Rank Fusion (RRF) scores across multiple ranked lists.
    RRF score = sum(1 / (c + rank_i)) for each rank list.
    """
    rrf_scores: Dict[Any, float] = {}
    for r_list in ranked_lists:
        for rank, item_id in enumerate(r_list):
            rrf_scores[item_id] = rrf_scores.get(item_id, 0.0) + (1.0 / (c + rank + 1))
    return rrf_scores

def perform_hybrid_rerank(
    query: str,
    candidates: List[Dict[str, Any]],
    text_key: str = "document_text",
    top_k: int = 3,
    use_cross_encoder: bool = True
) -> List[Dict[str, Any]]:
    """
    Performs full hybrid fusion on candidates:
    1. Computes BM25 ranks across candidate texts.
    2. Fuses with initial Dense ranks via RRF.
    3. Reranks top RRF candidates via FlashRank cross-encoder.
    """
    if not candidates:
        return []

    if len(candidates) <= 1:
        return candidates[:top_k]

    # 1. Dense rank order (candidates are assumed already sorted by vector distance/similarity)
    dense_ids = list(range(len(candidates)))

    # 2. BM25 rank order
    corpus_tokens = [tokenize_for_bm25(c.get(text_key, "")) for c in candidates]
    query_tokens = tokenize_for_bm25(query)

    try:
        bm25 = BM25Okapi(corpus_tokens)
        bm25_scores = bm25.get_scores(query_tokens)
        # Sort indices descending by BM25 score
        bm25_ids = sorted(range(len(candidates)), key=lambda i: bm25_scores[i], reverse=True)
    except Exception as e:
        logger.warning(f"[HybridSearch] BM25 computation fallback: {e}")
        bm25_ids = list(dense_ids)

    # 3. Reciprocal Rank Fusion
    rrf_scores = reciprocal_rank_fusion([dense_ids, bm25_ids], c=60)
    
    # Sort candidates by RRF score
    sorted_by_rrf_indices = sorted(range(len(candidates)), key=lambda i: rrf_scores.get(i, 0.0), reverse=True)
    fused_candidates = []
    for idx in sorted_by_rrf_indices:
        cand = dict(candidates[idx])
        cand["rrf_score"] = round(rrf_scores.get(idx, 0.0), 6)
        cand["bm25_score"] = round(float(bm25_scores[idx]) if 'bm25_scores' in locals() else 0.0, 4)
        fused_candidates.append(cand)

    logger.info(f"[HybridSearch] RRF fused {len(candidates)} candidates (dense + BM25)")

    # 4. FlashRank Cross-Encoder Reranking
    if use_cross_encoder:
        reranked = rerank_passages(
            query=query,
            passages=fused_candidates,
            text_key=text_key,
            top_k=top_k
        )
        return reranked

    return fused_candidates[:top_k]
