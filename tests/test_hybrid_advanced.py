import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.db.duckdb_client import get_duckdb_conn
from src.db.excel_engine import ingest_arbitrary_excel_to_duckdb
from src.db.excel_vector_engine import (
    search_excel_vectors,
    hydrate_vector_matches,
    compute_mmr_indices
)
from src.tools.batch_semantic_tools import aggregate_free_text_semantics
from src.agent.prompts import PLANNER_SYSTEM_PROMPT, create_dynamic_planner_prompt

class TestHybridAdvanced(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Ingest Excel to ensure DuckDB and Vector DB have tables + FTS indexes if not already present
        table_name = "retail_business_sales_inventory_business_policies"
        already_ingested = False
        try:
            with get_duckdb_conn(read_only=True) as conn:
                tables = [r[0] for r in conn.execute("SHOW TABLES;").fetchall()]
                if table_name in tables:
                    already_ingested = True
        except Exception:
            already_ingested = False

        if not already_ingested:
            excel_path = settings.DATA_DIR / "retail_business_sales_inventory.xlsx"
            if excel_path.exists():
                ingest_arbitrary_excel_to_duckdb(excel_path)

    def test_duckdb_bm25_fts_keyword_search(self):
        """DuckDB FTS BM25 index allows instant keyword matching and counting in SQL."""
        table_name = "retail_business_sales_inventory_business_policies"
        with get_duckdb_conn(read_only=True) as conn:
            # Query for policies mentioning 'refund'
            sql = f"""
                SELECT COUNT(*) 
                FROM {table_name} 
                WHERE fts_main_{table_name}.match_bm25(_row_id, 'refund') IS NOT NULL;
            """
            count = conn.execute(sql).fetchone()[0]
            self.assertGreaterEqual(count, 1)

    def test_mmr_diversity_logic(self):
        """MMR suppresses identical duplicates in favor of diverse angles."""
        q = [1.0, 0.0, 0.0, 0.0]
        c1 = [0.95, 0.05, 0.0, 0.0]   # highly relevant angle 1
        c2 = [0.94, 0.06, 0.0, 0.0]   # duplicate of angle 1
        c3 = [0.70, 0.0, 0.70, 0.0]   # diverse angle 2, still relevant

        sel = compute_mmr_indices([c1, c2, c3], q, top_k=2, lambda_param=0.5)
        self.assertEqual(sel, [0, 2])

    def test_mmr_vector_search_execution(self):
        """search_excel_vectors with use_mmr returns diverse hydrated records."""
        table_name = "retail_business_sales_inventory_business_policies"
        matches = search_excel_vectors(
            query="policy rules on damaged items and returns",
            table_name=table_name,
            top_k=2,
            use_mmr=True
        )
        self.assertGreater(len(matches), 0)
        self.assertIn("_row_id", matches[0])
        self.assertIn("document_text", matches[0])

    def test_batch_semantic_aggregation_tool(self):
        """aggregate_free_text_semantics calculates exact counts and topic percentages."""
        table_name = "retail_business_sales_inventory_business_policies"
        result = aggregate_free_text_semantics.invoke({
            "table_name": table_name,
            "column_name": "policy_details",
            "target_concept": "return, refund, or exchange procedures"
        })
        self.assertIn("EVALUATION RESULTS", result)
        self.assertIn("Match Percentage", result)
        self.assertIn("TOP RECURRING TOPIC BREAKDOWN", result)

    def test_prompt_caching_prefix_invariance(self):
        """Planner prompt maintains immutable static prefix from index 0."""
        context = "Table: test_table (Total Rows: 10)\n  - col [VARCHAR]"
        prompt = create_dynamic_planner_prompt(context)
        self.assertTrue(prompt.content.startswith(PLANNER_SYSTEM_PROMPT.content))
        self.assertIn("aggregate_free_text_semantics", prompt.content)
        self.assertIn("match_bm25", prompt.content)

if __name__ == "__main__":
    unittest.main()

