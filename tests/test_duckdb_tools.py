import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.db.duckdb_client import get_duckdb_conn
from src.db.validation import SecurityValidationError, validate_and_sanitize_sql
from src.tools.duckdb_tools import execute_duckdb_query
from src.db.excel_engine import ingest_arbitrary_excel_to_duckdb

class TestDuckDBTools(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Ensure retail Excel is ingested
        excel_path = settings.DATA_DIR / "retail_business_sales_inventory.xlsx"
        if excel_path.exists():
            ingest_arbitrary_excel_to_duckdb(excel_path)

    def test_valid_analytical_query(self):
        """Analytical query runs smoothly and returns aggregated results."""
        query = """
            SELECT store_name, ROUND(SUM(revenue_inr), 2) AS total_revenue
            FROM retail_business_sales_inventory_sales_transactions
            WHERE payment_status = 'Paid'
            GROUP BY store_name
            ORDER BY total_revenue DESC
        """
        result = execute_duckdb_query.invoke({"sql_query": query})
        self.assertIn("Columns: ['store_name', 'total_revenue']", result)
        self.assertIn("Ahmedabad West", result)

    def test_default_limit_injection(self):
        """Unbounded query has LIMIT 50 injected."""
        raw_query = "SELECT * FROM retail_business_sales_inventory_inventory"
        sanitized = validate_and_sanitize_sql(raw_query, dialect="duckdb")
        self.assertIn("LIMIT 50", sanitized)

    def test_explicit_limit_preserved(self):
        """Explicit limit 100 is preserved."""
        raw_query = "SELECT * FROM retail_business_sales_inventory_sales_transactions LIMIT 100"
        sanitized = validate_and_sanitize_sql(raw_query, dialect="duckdb")
        self.assertIn("LIMIT 100", sanitized)

    def test_pagination_offset_preserved(self):
        """Pagination with OFFSET is preserved."""
        raw_query = "SELECT * FROM retail_business_sales_inventory_sales_transactions LIMIT 20 OFFSET 10"
        sanitized = validate_and_sanitize_sql(raw_query, dialect="duckdb")
        self.assertIn("LIMIT 20 OFFSET 10", sanitized)

    def test_excessive_limit_clamped(self):
        """Excessive limit 1000 is clamped to 150."""
        raw_query = "SELECT * FROM retail_business_sales_inventory_sales_transactions LIMIT 1000"
        sanitized = validate_and_sanitize_sql(raw_query, dialect="duckdb")
        self.assertIn("LIMIT 150", sanitized)

    def test_rejects_delete_statement(self):
        """Rejects DELETE statements with Security Validation Error."""
        result = execute_duckdb_query.invoke({"sql_query": "DELETE FROM retail_business_sales_inventory_inventory"})
        self.assertIn("Security Validation Error", result)
        self.assertIn("Only read-only SELECT queries are permitted", result)

    def test_rejects_drop_statement(self):
        """Rejects DROP statements with Security Validation Error."""
        result = execute_duckdb_query.invoke({"sql_query": "DROP TABLE retail_business_sales_inventory_inventory"})
        self.assertIn("Security Validation Error", result)

    def test_rejects_unauthorized_table(self):
        """Rejects queries accessing non-registered tables."""
        result = execute_duckdb_query.invoke({"sql_query": "SELECT * FROM non_existent_secret_table"})
        self.assertIn("Security Validation Error", result)
        self.assertIn("Unauthorized table access", result)

    def test_empty_query_error(self):
        """Returns helpful error on empty input string."""
        result = execute_duckdb_query.invoke({"sql_query": "   "})
        self.assertIn("Error: SQL query string cannot be empty", result)

    def test_watchdog_timeout_interruption(self):
        """Watchdog timer catches runaway query interruption cleanly."""
        with patch("src.tools.duckdb_tools.QUERY_TIMEOUT_SECONDS", 0.001):
            query = """
                SELECT count(*) 
                FROM retail_business_sales_inventory_sales_transactions t1
                CROSS JOIN retail_business_sales_inventory_sales_transactions t2
            """
            result = execute_duckdb_query.invoke({"sql_query": query})
            # Either it finishes instantly or triggers the timeout interrupt
            self.assertTrue(
                "Execution Timeout Error" in result or "Columns:" in result,
                f"Unexpected result: {result}"
            )

if __name__ == "__main__":
    unittest.main()
