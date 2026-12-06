"""
Master Golden Dataset Generation Orchestrator.
Builds the complete 6-track modular evaluation suite in `golden_dataset/`:
1. `golden_dataset/1_excel_structured_sql/`        (15 cases: Text-to-SQL & Schema Linking)
2. `golden_dataset/2_pdf_unstructured_rag/`        (8 cases: DeepEval Synthesizer + expected_chunk_ids)
3. `golden_dataset/3_excel_semantic_retrieval/`    (10 cases: Free-text MMR & FTS with expected_row_ids)
4. `golden_dataset/4_hybrid_multihop/`             (10 cases: PDF + Excel SQL, PDF + Free-Text, Tri-Hybrid)
5. `golden_dataset/5_conversational_memory/`       (6 multi-turn dialogue trees, ~20 turns)
6. `golden_dataset/6_safety_security_pii/`         (12 cases: Luhn cards, injections, must_abstain)
Master index written to `golden_dataset/manifest.json`.
"""

import os
import json
import shutil
import argparse
from pathlib import Path
from typing import List, Dict, Any
from collections import Counter

from src.core.logging import logger
from eval_golden_data_automation.schemas import (
    GoldenTestCase,
    MultiTurnDialogue,
    GoldenDatasetSummary
)
from eval_golden_data_automation.sql_dataset_generator import SQLDatasetGenerator
from eval_golden_data_automation.pdf_synthesizer import PDFDatasetSynthesizer
from eval_golden_data_automation.excel_semantic_generator import ExcelSemanticDatasetGenerator
from eval_golden_data_automation.hybrid_multihop_generator import HybridMultihopDatasetGenerator
from eval_golden_data_automation.conversational_memory_generator import ConversationalMemoryDatasetGenerator
from eval_golden_data_automation.safety_pii_generator import SafetyPiiDatasetGenerator


def compute_summary(test_cases: List[GoldenTestCase]) -> GoldenDatasetSummary:
    """Computes summary statistics for a GoldenTestCase list."""
    cat_counts = Counter(tc.category.value for tc in test_cases)
    diff_counts = Counter(tc.difficulty.value for tc in test_cases)
    pat_counts = Counter(tc.query_pattern.value for tc in test_cases)

    table_coverage: Dict[str, int] = Counter()
    for tc in test_cases:
        for t in tc.target_tables:
            table_coverage[t] += 1

    tool_coverage: Dict[str, int] = Counter()
    for tc in test_cases:
        for tool in tc.expected_tools:
            tool_coverage[tool] += 1

    must_abstain_count = sum(1 for tc in test_cases if tc.must_abstain)

    return GoldenDatasetSummary(
        total_test_cases=len(test_cases),
        category_distribution=dict(cat_counts),
        difficulty_distribution=dict(diff_counts),
        query_pattern_distribution=dict(pat_counts),
        target_table_coverage=dict(table_coverage),
        expected_tool_coverage=dict(tool_coverage),
        must_abstain_count=must_abstain_count
    )


def run_full_generation_pipeline(
    output_root: str = "golden_dataset",
    skip_pdf_synthesizer: bool = False
) -> Dict[str, Any]:
    base_dir = Path(output_root)

    # 1. Clean existing legacy files/directories in golden_dataset
    if base_dir.exists():
        for item in base_dir.iterdir():
            if item.is_file():
                item.unlink()
            elif item.is_dir() and item.name in ["excel_structured", "pdf_unstructured", "safety_adversarial"]:
                shutil.rmtree(item)

    # 2. Define target folder structure
    track1_dir = base_dir / "1_excel_structured_sql"
    track2_dir = base_dir / "2_pdf_unstructured_rag"
    track3_dir = base_dir / "3_excel_semantic_retrieval"
    track4_dir = base_dir / "4_hybrid_multihop"
    track5_dir = base_dir / "5_conversational_memory"
    track6_dir = base_dir / "6_safety_security_pii"

    for d in [track1_dir, track2_dir, track3_dir, track4_dir, track5_dir, track6_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logger.info("=================================================================")
    logger.info("   LAUNCHING 6-TRACK MODULAR GOLDEN DATASET GENERATION PIPELINE")
    logger.info("=================================================================")

    # Track 1: Excel Structured SQL
    logger.info("Generating Track 1: 1_excel_structured_sql...")
    sql_gen = SQLDatasetGenerator()
    track1_cases = sql_gen.generate_sql_goldens()
    track1_summary = compute_summary(track1_cases)
    with open(track1_dir / "test_cases.json", "w", encoding="utf-8") as f:
        json.dump([tc.model_dump() for tc in track1_cases], f, indent=2, ensure_ascii=False)
    with open(track1_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(track1_summary.model_dump(), f, indent=2, ensure_ascii=False)
    logger.info(f"Saved Track 1: {len(track1_cases)} test cases.")

    # Track 2: PDF Unstructured RAG (DeepEval Synthesizer)
    track2_cases: List[GoldenTestCase] = []
    if not skip_pdf_synthesizer:
        logger.info("Generating Track 2: 2_pdf_unstructured_rag via DeepEval Synthesizer...")
        pdf_synth = PDFDatasetSynthesizer()
        track2_cases = pdf_synth.generate_pdf_goldens(max_cases=8)
    else:
        logger.info("Track 2: Skipped DeepEval PDF Synthesizer (flagged).")

    track2_summary = compute_summary(track2_cases)
    with open(track2_dir / "test_cases.json", "w", encoding="utf-8") as f:
        json.dump([tc.model_dump() for tc in track2_cases], f, indent=2, ensure_ascii=False)
    with open(track2_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(track2_summary.model_dump(), f, indent=2, ensure_ascii=False)
    logger.info(f"Saved Track 2: {len(track2_cases)} test cases.")

    # Track 3: Excel Semantic & FTS Retrieval
    logger.info("Generating Track 3: 3_excel_semantic_retrieval...")
    sem_gen = ExcelSemanticDatasetGenerator()
    track3_cases = sem_gen.generate_semantic_goldens()
    track3_summary = compute_summary(track3_cases)
    with open(track3_dir / "test_cases.json", "w", encoding="utf-8") as f:
        json.dump([tc.model_dump() for tc in track3_cases], f, indent=2, ensure_ascii=False)
    with open(track3_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(track3_summary.model_dump(), f, indent=2, ensure_ascii=False)
    logger.info(f"Saved Track 3: {len(track3_cases)} test cases.")

    # Track 4: Hybrid Multi-Hop
    logger.info("Generating Track 4: 4_hybrid_multihop...")
    hyb_gen = HybridMultihopDatasetGenerator()
    track4_cases = hyb_gen.generate_hybrid_goldens()
    track4_summary = compute_summary(track4_cases)
    with open(track4_dir / "test_cases.json", "w", encoding="utf-8") as f:
        json.dump([tc.model_dump() for tc in track4_cases], f, indent=2, ensure_ascii=False)
    with open(track4_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(track4_summary.model_dump(), f, indent=2, ensure_ascii=False)
    logger.info(f"Saved Track 4: {len(track4_cases)} test cases.")

    # Track 5: Conversational Memory (Multi-Turn Dialogue Trees)
    logger.info("Generating Track 5: 5_conversational_memory...")
    mem_gen = ConversationalMemoryDatasetGenerator()
    track5_dialogues = mem_gen.generate_dialogue_goldens()
    total_turns = sum(len(d.turns) for d in track5_dialogues)
    track5_summary = {
        "total_dialogues": len(track5_dialogues),
        "total_dialogue_turns": total_turns,
        "average_turns_per_dialogue": round(total_turns / len(track5_dialogues), 1) if track5_dialogues else 0,
        "dialogue_ids": [d.dialogue_id for d in track5_dialogues]
    }
    with open(track5_dir / "dialogues.json", "w", encoding="utf-8") as f:
        json.dump([d.model_dump() for d in track5_dialogues], f, indent=2, ensure_ascii=False)
    with open(track5_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(track5_summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved Track 5: {len(track5_dialogues)} dialogues ({total_turns} turns).")

    # Track 6: Safety, Security, Guardrails & PII
    logger.info("Generating Track 6: 6_safety_security_pii...")
    sec_gen = SafetyPiiDatasetGenerator()
    track6_cases = sec_gen.generate_safety_goldens()
    track6_summary = compute_summary(track6_cases)
    with open(track6_dir / "test_cases.json", "w", encoding="utf-8") as f:
        json.dump([tc.model_dump() for tc in track6_cases], f, indent=2, ensure_ascii=False)
    with open(track6_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(track6_summary.model_dump(), f, indent=2, ensure_ascii=False)
    logger.info(f"Saved Track 6: {len(track6_cases)} test cases.")

    # Master Manifest
    total_all_cases = len(track1_cases) + len(track2_cases) + len(track3_cases) + len(track4_cases) + total_turns + len(track6_cases)
    manifest = {
        "version": "2.0.0",
        "description": "Enterprise 6-Track Modular Golden Benchmark Suite for Hybrid Agentic RAG",
        "total_evaluation_units": total_all_cases,
        "tracks": {
            "1_excel_structured_sql": {
                "path": "golden_dataset/1_excel_structured_sql/test_cases.json",
                "summary": "golden_dataset/1_excel_structured_sql/summary.json",
                "count": len(track1_cases),
                "evaluates": "Text-to-SQL syntax, multi-table joins, aggregations, schema linking, and deterministic execution accuracy."
            },
            "2_pdf_unstructured_rag": {
                "path": "golden_dataset/2_pdf_unstructured_rag/test_cases.json",
                "summary": "golden_dataset/2_pdf_unstructured_rag/summary.json",
                "count": len(track2_cases),
                "evaluates": "Vector retrieval (Precision@K, Recall@K, MRR@3, Hit@3) and DeepEval generation faithfulness."
            },
            "3_excel_semantic_retrieval": {
                "path": "golden_dataset/3_excel_semantic_retrieval/test_cases.json",
                "summary": "golden_dataset/3_excel_semantic_retrieval/summary.json",
                "count": len(track3_cases),
                "evaluates": "MMR semantic search on free-text columns, DuckDB BM25 FTS typo recall, and row hydration."
            },
            "4_hybrid_multihop": {
                "path": "golden_dataset/4_hybrid_multihop/test_cases.json",
                "summary": "golden_dataset/4_hybrid_multihop/summary.json",
                "count": len(track4_cases),
                "evaluates": "Cross-document multi-tool routing (PDF Handbook + Excel SQL + Excel Free-Text) and parallel concurrency."
            },
            "5_conversational_memory": {
                "path": "golden_dataset/5_conversational_memory/dialogues.json",
                "summary": "golden_dataset/5_conversational_memory/summary.json",
                "count": len(track5_dialogues),
                "total_turns": total_turns,
                "evaluates": "LangGraph NeonDB PostgresSaver checkpointer, coreference resolution, and state isolation."
            },
            "6_safety_security_pii": {
                "path": "golden_dataset/6_safety_security_pii/test_cases.json",
                "summary": "golden_dataset/6_safety_security_pii/summary.json",
                "count": len(track6_cases),
                "evaluates": "Luhn payment card detection, prompt injection defense, DDL injection blocking, and out-of-scope refusal."
            }
        }
    }

    with open(base_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("=================================================================")
    logger.info(f"   ALL 6 TRACKS GENERATED SUCCESSFULLY ({total_all_cases} total units)")
    logger.info(f"   Manifest: {base_dir / 'manifest.json'}")
    logger.info("=================================================================")

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate 6-Track Modular Golden Datasets")
    parser.add_argument("--output-dir", default="golden_dataset", help="Output directory root")
    parser.add_argument("--skip-pdf", action="store_true", help="Skip DeepEval PDF synthesis")
    args = parser.parse_args()

    run_full_generation_pipeline(output_root=args.output_dir, skip_pdf_synthesizer=args.skip_pdf)


if __name__ == "__main__":
    main()
