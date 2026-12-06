import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.db.excel_engine import ingest_arbitrary_excel_to_duckdb
from src.db.schema_linker import (
    link_relevant_tables,
    get_linked_schema_context_for_query,
    extract_query_tokens,
    is_followup_or_ambiguous
)
from src.agent.prompts import create_dynamic_planner_prompt, PLANNER_SYSTEM_PROMPT

class TestSchemaLinking(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Ensure retail Excel is ingested in DuckDB
        excel_path = settings.DATA_DIR / "retail_business_sales_inventory.xlsx"
        if excel_path.exists():
            ingest_arbitrary_excel_to_duckdb(excel_path)

    def test_extract_query_tokens(self):
        tokens = extract_query_tokens("What is the total revenue in Pune Market store?")
        self.assertIn("revenue", tokens)
        self.assertIn("pune", tokens)
        self.assertIn("market", tokens)
        self.assertIn("store", tokens)
        self.assertNotIn("what", tokens)
        self.assertNotIn("is", tokens)

    def test_is_followup_or_ambiguous(self):
        self.assertTrue(is_followup_or_ambiguous("What about in Ahmedabad West?"))
        self.assertTrue(is_followup_or_ambiguous("Show me that for April too"))
        self.assertTrue(is_followup_or_ambiguous("Can you do the same for Mumbai?"))
        self.assertFalse(is_followup_or_ambiguous("List total sales for Bangalore Central"))

    def test_schema_linking_inventory_query(self):
        """Query asking for stock and reorder links to inventory table."""
        linked = link_relevant_tables("Which products need reordering because current stock is low?", max_tables=2)
        self.assertGreater(len(linked), 0)
        self.assertTrue(any("inventory" in t for t in linked))

    def test_schema_linking_sales_query(self):
        """Query asking for store revenue links to sales_transactions and store_catalog."""
        linked = link_relevant_tables("Calculate total revenue for Pune Market on completed sales", max_tables=2)
        self.assertGreater(len(linked), 0)
        matched_any = any("sales_transactions" in t or "store_catalog" in t for t in linked)
        self.assertTrue(matched_any)

    def test_multiturn_active_table_retention(self):
        """Ambiguous follow-up retains active_tables from state."""
        active = ["retail_business_sales_inventory_sales_transactions"]
        linked = link_relevant_tables("What about in Ahmedabad West?", active_tables=active, max_tables=2)
        self.assertIn("retail_business_sales_inventory_sales_transactions", linked)

    def test_multiturn_pronoun_resolution(self):
        """Query with pronoun 'that' and 'too' retains previous table."""
        active = ["retail_business_sales_inventory_sales_transactions"]
        linked = link_relevant_tables("Show me that for April too", active_tables=active, max_tables=2)
        self.assertEqual(linked[0], "retail_business_sales_inventory_sales_transactions")

    def test_linked_schema_context_generation(self):
        """Generated schema context includes columns and sample values."""
        context = get_linked_schema_context_for_query("revenue and profit for products", max_tables=2)
        self.assertIn("Table:", context)
        self.assertIn("- ", context)

    def test_dynamic_planner_prompt_enrichment(self):
        """Dynamic prompt incorporates linked tables when relevant."""
        context = get_linked_schema_context_for_query("inventory stock levels", max_tables=1)
        prompt = create_dynamic_planner_prompt(context)
        self.assertIn("DYNAMIC CONTEXT (SCHEMA LINKING)", prompt.content)
        self.assertIn("retail_business_sales_inventory_inventory", prompt.content)

    def test_dynamic_planner_prompt_fallback_when_empty(self):
        """When no schema context is provided, base prompt is returned."""
        prompt = create_dynamic_planner_prompt("")
        self.assertEqual(prompt.content, PLANNER_SYSTEM_PROMPT.content)

    def test_prompt_caching_prefix_invariance(self):
        """Guarantees static prefix is strictly at index 0 for 50-90% caching hits."""
        context = get_linked_schema_context_for_query("inventory stock levels", max_tables=1)
        prompt = create_dynamic_planner_prompt(context)
        self.assertTrue(prompt.content.startswith(PLANNER_SYSTEM_PROMPT.content))
        self.assertTrue(prompt.content.endswith("matching these table and column names."))

if __name__ == "__main__":
    unittest.main()
