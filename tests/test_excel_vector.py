import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.db.duckdb_client import get_duckdb_conn
from src.db.chroma_client import get_excel_free_text_collection, reset_excel_free_text_collection
from src.db.excel_engine import ingest_arbitrary_excel_to_duckdb
from src.db.excel_vector_engine import (
    index_table_free_text_columns,
    search_excel_vectors,
    hydrate_vector_matches,
    sanitize_chroma_metadata
)
from src.tools.excel_vector_tools import search_excel_free_text

class TestExcelVectorEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # 1. Ensure Excel is ingested into DuckDB
        excel_path = settings.DATA_DIR / "retail_business_sales_inventory.xlsx"
        if excel_path.exists():
            ingest_arbitrary_excel_to_duckdb(excel_path)

    def test_sanitize_chroma_metadata(self):
        """Sanitizer handles None, nan, and converts to primitive types."""
        raw = {
            "store_name": "Pune Market",
            "revenue": 1499.50,
            "missing_field": None,
            "complex_list": [1, 2, 3]
        }
        clean = sanitize_chroma_metadata(raw)
        self.assertEqual(clean["store_name"], "Pune Market")
        self.assertEqual(clean["revenue"], 1499.50)
        self.assertEqual(clean["missing_field"], "")
        self.assertEqual(clean["complex_list"], "[1, 2, 3]")

    def test_index_free_text_columns(self):
        """Free-text columns (e.g. policy_details) are indexed with _row_id."""
        table_name = "retail_business_sales_inventory_business_policies"
        indexed_count = index_table_free_text_columns(
            table_name=table_name,
            sheet_name="Business_Policies",
            free_text_columns=["policy_details"]
        )
        self.assertGreater(indexed_count, 0)

        # Check ChromaDB collection count
        collection = get_excel_free_text_collection()
        self.assertGreaterEqual(collection.count(), indexed_count)

    def test_semantic_vector_search(self):
        """Semantic search finds policy regarding returns and damaged goods."""
        matches = search_excel_vectors(
            query="damaged goods return policy refund window",
            table_name="retail_business_sales_inventory_business_policies",
            top_k=2
        )
        self.assertGreater(len(matches), 0)
        first_match = matches[0]
        self.assertIn("_row_id", first_match)
        self.assertGreater(first_match["_row_id"], 0)
        self.assertIn("metadata", first_match)
        self.assertEqual(first_match["table_name"], "retail_business_sales_inventory_business_policies")

    def test_relational_hydration_by_row_id(self):
        """Relational hydration pulls complete DuckDB record matching _row_id."""
        table_name = "retail_business_sales_inventory_business_policies"
        hydrated = hydrate_vector_matches(table_name=table_name, row_ids=[1, 2])
        self.assertEqual(len(hydrated), 2)
        self.assertIn("topic", hydrated[0])
        self.assertIn("policy_details", hydrated[0])
        self.assertIn("_row_id", hydrated[0])

    def test_search_excel_free_text_tool_invocation(self):
        """search_excel_free_text tool returns hydrated string results."""
        result = search_excel_free_text.invoke({
            "query": "damaged or defective items refund",
            "table_name": "retail_business_sales_inventory_business_policies"
        })
        self.assertIn("SEMANTIC MATCHES FOUND", result)
        self.assertIn("Columns:", result)
        self.assertIn("policy_details", result)

    def test_idempotent_reindexing(self):
        """Re-indexing clears previous table vectors to avoid duplicates."""
        table_name = "retail_business_sales_inventory_business_policies"
        count1 = index_table_free_text_columns(table_name, "Business_Policies", ["policy_details"])
        count2 = index_table_free_text_columns(table_name, "Business_Policies", ["policy_details"])
        self.assertEqual(count1, count2)

if __name__ == "__main__":
    unittest.main()

