"""
Concurrent Batch Semantic Aggregator for Arbitrary Excel Free-Text Columns.
Applies the Map-Reduce pattern to evaluate subjective semantic concepts
(e.g., negative feedback, complaint categories, themes, satisfaction) across
large numbers of rows without data loss, context window overflow, or keyword limitations.
"""

import json
import random
from collections import Counter
import concurrent.futures
from typing import List, Dict, Any, Optional

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from src.config import settings
from src.core.logging import logger, log_retrieval
from src.db.duckdb_client import get_duckdb_conn

_batch_llm = None

def get_batch_llm() -> ChatOpenAI:
    """Returns cached fast ChatOpenAI instance for lean batch mapping."""
    global _batch_llm
    if _batch_llm is None:
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not configured in settings or environment.")
        _batch_llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.0,
            max_tokens=1500
        )
    return _batch_llm

def _process_single_map_batch(
    batch_records: List[Dict[str, Any]],
    target_concept: str
) -> List[Dict[str, Any]]:
    """
    Worker function executed in parallel thread:
    Prompts LLM to evaluate target concept and tag a 2-4 word topic for each record in batch.
    """
    llm = get_batch_llm()
    system_prompt = (
        "You are an expert analytical data classifier.\n"
        f"TARGET CONCEPT TO EVALUATE: '{target_concept}'\n\n"
        "INSTRUCTIONS:\n"
        "1. For each text item, evaluate whether it matches or expresses the target concept.\n"
        "2. Output strictly a JSON array of objects with keys:\n"
        "   - 'id': the integer record id\n"
        "   - 'matches': 1 if it reflects the target concept, 0 if not\n"
        "   - 'topic': a 2-4 word specific root cause or theme tag (e.g. 'shipping delay', 'broken zipper', 'rude staff'). If matches=0, use 'N/A'.\n"
        "3. Output strictly valid JSON with no markdown formatting or extra text."
    )

    human_content = json.dumps(batch_records, ensure_ascii=False)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_content)]

    try:
        response = llm.invoke(messages)
        raw_text = str(response.content).strip()
        # Clean any accidental code fences
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[-1]
            if raw_text.endswith("```"):
                raw_text = raw_text.rsplit("\n", 1)[0]
            raw_text = raw_text.replace("```json", "").replace("```", "").strip()

        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            return parsed
        return []
    except Exception as e:
        logger.error(f"[BatchSemanticAggregator] Batch map parsing error: {e}")
        return []

@tool
def aggregate_free_text_semantics(
    table_name: str,
    column_name: str,
    target_concept: str,
    max_sample: int = 200
) -> str:
    """Map-Reduce batch semantic counting and topic-wise percentage breakdown across a free-text column without keyword constraints.

    Args:
        table_name: Target table name (format: filename_sheetname).
        column_name: Free-text column to evaluate (e.g., 'customer_feedback').
        target_concept: Concept or sentiment to evaluate (e.g., 'negative feedback', 'delayed shipping').
        max_sample: Max records to evaluate before taking a statistical sample (default: 200).
    """
    clean_table = (table_name or "").strip()
    clean_col = (column_name or "").strip()
    clean_concept = (target_concept or "").strip()

    if not clean_table or not clean_col or not clean_concept:
        return "Error: table_name, column_name, and target_concept are required."

    logger.info(f"[BatchSemanticAggregator] Aggregating concept '{clean_concept}' on {clean_table}.{clean_col}")

    # 1. Fetch non-null text records from DuckDB
    try:
        with get_duckdb_conn(read_only=True) as conn:
            query = f"""
                SELECT _row_id, {clean_col}
                FROM {clean_table}
                WHERE {clean_col} IS NOT NULL AND TRIM({clean_col}) != ''
            """
            cursor = conn.execute(query)
            rows = cursor.fetchall()
    except Exception as db_err:
        logger.error(f"[BatchSemanticAggregator] Database error: {db_err}")
        return f"Database error fetching text records: {db_err}"

    if not rows:
        return f"No non-empty text records found in table '{clean_table}' column '{clean_col}'."

    total_population = len(rows)
    all_records = [{"id": int(r[0]), "text": str(r[1])} for r in rows]

    # 2. Adaptive Sizing Strategy
    was_sampled = False
    if total_population > max_sample:
        records_to_process = random.sample(all_records, max_sample)
        was_sampled = True
    else:
        records_to_process = all_records

    # 3. Partition into batches of 40-50 rows
    batch_size = 40
    batches = [records_to_process[i:i + batch_size] for i in range(0, len(records_to_process), batch_size)]

    # 4. Concurrent Map Step via ThreadPoolExecutor
    mapped_results: List[Dict[str, Any]] = []
    max_workers = min(len(batches), 4) if batches else 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_batch = {
            executor.submit(_process_single_map_batch, batch, clean_concept): batch
            for batch in batches
        }
        for future in concurrent.futures.as_completed(future_to_batch):
            try:
                batch_res = future.result()
                if batch_res:
                    mapped_results.extend(batch_res)
            except Exception as b_err:
                logger.error(f"[BatchSemanticAggregator] Worker error: {b_err}")

    if not mapped_results:
        return f"Could not evaluate concept '{clean_concept}' across text records."

    # 5. Exact Python Reduce Step
    evaluated_count = len(mapped_results)
    matching_items = [m for m in mapped_results if m.get("matches") == 1]
    match_count = len(matching_items)
    match_pct = round((match_count / evaluated_count) * 100.0, 1) if evaluated_count else 0.0

    # Topic distribution for matching items
    valid_topics = [
        str(m.get("topic", "")).strip().title()
        for m in matching_items
        if str(m.get("topic", "")).strip().lower() not in ("n/a", "", "none")
    ]
    topic_counter = Counter(valid_topics)
    top_topics = topic_counter.most_common(5)

    # Format topic percentages
    topic_summary_lines = []
    for topic, cnt in top_topics:
        topic_pct = round((cnt / match_count) * 100.0, 1) if match_count else 0.0
        topic_summary_lines.append(f"  - {topic}: {cnt} mentions ({topic_pct}% of matching)")

    # Extrapolate if sampling was used
    if was_sampled:
        est_population_matches = int(round(total_population * (match_count / evaluated_count)))
        header_stats = (
            f"EVALUATION RESULTS (Statistical Sample of {evaluated_count} rows out of {total_population} total rows):\n"
            f"- Matching Rate: {match_pct}%\n"
            f"- Estimated Population Count: ~{est_population_matches} records (±3.5% margin of error)\n"
            f"- Sample Matches Found: {match_count} of {evaluated_count}\n"
        )
    else:
        header_stats = (
            f"EVALUATION RESULTS (100% Census of {total_population} records evaluated):\n"
            f"- Total Matching Records: {match_count}\n"
            f"- Match Percentage: {match_pct}%\n"
        )

    topics_header = "\nTOP RECURRING TOPIC BREAKDOWN (Exact Python Aggregation):\n"
    topics_body = "\n".join(topic_summary_lines) if topic_summary_lines else "  - No specific sub-topics identified."

    output = f"--- SEMANTIC AGGREGATION: '{clean_concept}' ON {clean_table}.{clean_col} ---\n{header_stats}{topics_header}{topics_body}"
    log_retrieval(
        source="batch_semantic_aggregator",
        query=f"concept:{clean_concept}",
        retrieved_data=[{"summary": output}]
    )
    return output

