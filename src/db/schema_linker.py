"""
Schema Linking Engine for Arbitrary Tabular Datasets.
Analyzes user queries against registered DuckDB table schemas in _table_catalog
to discover and inject ONLY the relevant table schema cards into the Planner prompt.

Supports:
- Multi-turn state management: Carries forward previously active tables across conversation turns.
- Ambiguous pronoun / anaphora resolution: Retains active tables when users ask follow-up questions
  (e.g., "Show me that for April too", "What about in Ahmedabad West?").
"""

import re
from difflib import SequenceMatcher
from typing import List, Dict, Any, Optional, Set, Tuple
from src.core.logging import logger
from src.db.excel_engine import get_all_table_summaries, get_system_prompt_schema_context

FOLLOWUP_PRONOUNS: Set[str] = {
    "that", "it", "them", "those", "this", "these", "too", "also",
    "same", "again", "about", "there", "what about", "how about"
}

def is_fuzzy_match(t1: str, t2: str, threshold: float = 0.78) -> bool:
    """Returns True if two tokens have high character similarity (resilient to typos)."""
    if len(t1) < 4 or len(t2) < 4:
        return False
    return SequenceMatcher(None, t1, t2).ratio() >= threshold

def extract_query_tokens(query: str) -> Set[str]:
    """Tokenizes query into lowercase word stems, stripping common stop words."""
    stop_words = {
        "what", "is", "the", "of", "and", "in", "for", "to", "a", "an", "on",
        "with", "show", "me", "get", "give", "find", "all", "each", "by", "from",
        "calculate", "identify", "tell", "how", "many", "much", "which", "are"
    }
    words = re.findall(r'[a-zA-Z0-9_]+', query.lower())
    return {w for w in words if len(w) > 1 and w not in stop_words}

def is_followup_or_ambiguous(user_query: str) -> bool:
    """Detects whether a user query is a follow-up or contains ambiguous pronouns."""
    q_lower = user_query.lower()
    for marker in FOLLOWUP_PRONOUNS:
        if re.search(r'\b' + re.escape(marker) + r'\b', q_lower):
            return True
    return False

def link_relevant_tables(
    user_query: str,
    active_tables: Optional[List[str]] = None,
    max_tables: int = 3
) -> List[str]:
    """
    Ranks registered DuckDB tables by relevance to the user's query.
    Uses multi-signal token scoring:
    - Sheet name matches (+15)
    - Column name matches (+8)
    - Distinct sample value matches (+4)
    - Multi-turn continuity boost for active_tables (+25) if query is follow-up/anaphoric
    """
    summaries = get_all_table_summaries()
    if not summaries:
        return []

    active_set = set(active_tables or [])
    query_tokens = extract_query_tokens(user_query)
    is_followup = is_followup_or_ambiguous(user_query)

    scores: List[Tuple[str, float]] = []

    for s in summaries:
        table_name = s["table_name"]
        sheet_name = s["sheet_name"].lower()
        cols_dict = s["columns"]
        score = 0.0

        # Multi-turn continuity: if table was active in previous turn and query is a follow-up
        if table_name in active_set:
            if is_followup or len(query_tokens) <= 3:
                score += 25.0

        # 1. Match in sheet name (+15 per exact token match, +12 for stem/substring, +10 for typo match)
        sheet_tokens = set(re.findall(r'[a-zA-Z0-9]+', sheet_name))
        for token in query_tokens:
            if token in sheet_tokens:
                score += 15.0
            elif any(len(st) >= 4 and (st in token or token in st) for st in sheet_tokens):
                score += 12.0
            elif any(is_fuzzy_match(token, st) for st in sheet_tokens):
                score += 10.0
            elif token in sheet_name or (len(token) >= 4 and token in sheet_name):
                score += 8.0

        # 2. Match in column names (+8 per column match, +6 for stem/substring, +5 for typo match)
        for col_name, meta in cols_dict.items():
            col_lower = col_name.lower()
            col_tokens = set(re.findall(r'[a-zA-Z0-9]+', col_lower))
            for token in query_tokens:
                if token in col_tokens:
                    score += 8.0
                elif any(len(ct) >= 4 and (ct in token or token in ct) for ct in col_tokens):
                    score += 6.0
                elif any(is_fuzzy_match(token, ct) for ct in col_tokens):
                    score += 5.0
                elif token in col_lower or (len(col_lower) >= 4 and col_lower in token):
                    score += 4.0

            # 3. Match in sample values (+4 per token match)
            for sample in meta.get("sample_values", []):
                sample_str = str(sample).lower()
                for token in query_tokens:
                    if token in sample_str or (len(token) >= 4 and token in sample_str):
                        score += 4.0

        if score > 0:
            scores.append((table_name, score))

    # Sort descending by score
    scores.sort(key=lambda x: x[1], reverse=True)

    if not scores:
        # If no explicit matches, preserve active tables or fallback to default top tables
        if active_tables:
            return active_tables[:max_tables]
        return [s["table_name"] for s in summaries[:max_tables]]

    selected_tables = [item[0] for item in scores[:max_tables]]
    logger.info(
        f"[SchemaLinker] Query '{user_query[:60]}...' (is_followup={is_followup}, active={active_tables}) "
        f"linked to tables: {selected_tables} (scores: {dict(scores[:max_tables])})"
    )
    return selected_tables

def get_linked_schema_context_for_query(
    user_query: str,
    active_tables: Optional[List[str]] = None,
    max_tables: int = 3
) -> str:
    """
    Main entrypoint for Upfront Planner:
    Discovers relevant tables for the user query (considering active_tables from state)
    and returns compact prompt context including both SQL tables and PDF documents catalog.
    """
    linked_tables = link_relevant_tables(user_query, active_tables=active_tables, max_tables=max_tables)
    table_context = get_system_prompt_schema_context(table_names=linked_tables)
    from src.db.pdf_engine import get_pdf_catalog_context_for_prompt
    pdf_context = get_pdf_catalog_context_for_prompt()
    return f"{table_context}\n\n{pdf_context}"
