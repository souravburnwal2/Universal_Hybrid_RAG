import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.db.duckdb_client import get_duckdb_conn, list_duckdb_tables
from src.db.excel_engine import (
    sanitize_identifier,
    detect_and_clean_headers,
    ingest_arbitrary_excel_to_duckdb,
    get_all_table_summaries,
    get_system_prompt_schema_context
)
import pandas as pd

class TestExcelEngine(unittest.TestCase):

    def test_sanitize_identifier(self):
        self.assertEqual(sanitize_identifier("Sales Transactions!"), "sales_transactions")
        self.assertEqual(sanitize_identifier("2025 Revenue Report"), "t_2025_revenue_report")
        self.assertEqual(sanitize_identifier("Order   Date / Time"), "order_date_time")

    def test_detect_and_clean_headers_with_banner(self):
        # Create a dataframe with a title banner in row 0
        raw_data = [
            ["CONFIDENTIAL QUARTERLY REPORT 2025", None, None],
            ["product_id", "product_name", "price"],
            ["PRD-01", "Keyboard", 1500],
            ["PRD-02", "Mouse", 500]
        ]
        df_raw = pd.DataFrame(raw_data)
        df_clean = detect_and_clean_headers(df_raw)

        self.assertIn("_row_id", df_clean.columns)
        self.assertIn("product_id", df_clean.columns)
        self.assertIn("product_name", df_clean.columns)
        self.assertIn("price", df_clean.columns)
        self.assertEqual(len(df_clean), 2)
        self.assertEqual(df_clean.iloc[0]["product_name"], "Keyboard")

    def test_ingest_retail_excel_into_duckdb(self):
        excel_path = settings.DATA_DIR / "retail_business_sales_inventory.xlsx"
        if not excel_path.exists():
            self.skipTest(f"Excel file not found at {excel_path}")

        summaries = ingest_arbitrary_excel_to_duckdb(excel_path)
        self.assertGreater(len(summaries), 0)

        # Check table names format: filename_sheetname
        for s in summaries:
            self.assertTrue(s["table_name"].startswith("retail_business_sales_inventory_"))
            self.assertIn("prompt_summary", s)
            self.assertGreater(s["row_count"], 0)

        # Verify DuckDB physically holds the tables
        tables = list_duckdb_tables()
        self.assertIn("retail_business_sales_inventory_sales_transactions", tables)
        self.assertIn("retail_business_sales_inventory_inventory", tables)
        self.assertIn("_table_catalog", tables)

        # Verify system prompt context output
        prompt_ctx = get_system_prompt_schema_context()
        self.assertIn("DATABASE SCHEMA CONTEXT", prompt_ctx)
        self.assertIn("retail_business_sales_inventory_sales_transactions", prompt_ctx)
        self.assertIn("revenue_inr", prompt_ctx)

        print("\n--- SAMPLE SYSTEM PROMPT SCHEMA CONTEXT GENERATED ---")
        # Print a short preview of the generated prompt context
        preview_tables = ["retail_business_sales_inventory_inventory", "retail_business_sales_inventory_sales_transactions"]
        print(get_system_prompt_schema_context(preview_tables))

if __name__ == "__main__":
    unittest.main()

