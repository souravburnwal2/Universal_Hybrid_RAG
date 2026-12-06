import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.db.validation import (
    validate_and_sanitize_sql,
    validate_retrieved_rows,
    SecurityValidationError,
    DataIntegrityValidationError,
    DEFAULT_LIMIT,
    MAX_LIMIT
)
from src.tools.duckdb_tools import execute_duckdb_query

class TestValidationLayer(unittest.TestCase):
    def test_sql_default_limit_injected(self):
        """Unbounded query receives default limit 50."""
        raw_sql = "SELECT * FROM sales_transactions WHERE Payment_Status = 'Paid'"
        sanitized = validate_and_sanitize_sql(raw_sql)
        self.assertIn(f"LIMIT {DEFAULT_LIMIT}", sanitized)

    def test_sql_explicit_valid_limit_preserved(self):
        """Explicit limit <= MAX_LIMIT is preserved (e.g. 100)."""
        raw_sql = "SELECT * FROM sales_transactions LIMIT 100"
        sanitized = validate_and_sanitize_sql(raw_sql)
        self.assertIn("LIMIT 100", sanitized)

    def test_sql_offset_preserved(self):
        """Pagination offset is preserved."""
        raw_sql = "SELECT * FROM sales_transactions LIMIT 100 OFFSET 50"
        sanitized = validate_and_sanitize_sql(raw_sql)
        self.assertIn("LIMIT 100 OFFSET 50", sanitized)

    def test_sql_excessive_limit_clamped(self):
        """Limit > MAX_LIMIT is clamped to MAX_LIMIT (150)."""
        raw_sql = "SELECT * FROM sales_transactions LIMIT 5000"
        sanitized = validate_and_sanitize_sql(raw_sql)
        self.assertIn(f"LIMIT {MAX_LIMIT}", sanitized)

    def test_sql_rejects_delete(self):
        """DELETE queries are rejected with SecurityValidationError."""
        with self.assertRaises(SecurityValidationError):
            validate_and_sanitize_sql("DELETE FROM sales_transactions WHERE Sale_ID = '1'")

    def test_sql_rejects_drop(self):
        """DROP TABLE queries are rejected with SecurityValidationError."""
        with self.assertRaises(SecurityValidationError):
            validate_and_sanitize_sql("DROP TABLE inventory")

    def test_sql_rejects_insert(self):
        """INSERT queries are rejected with SecurityValidationError."""
        with self.assertRaises(SecurityValidationError):
            validate_and_sanitize_sql("INSERT INTO inventory (Product_ID) VALUES ('PRD-999')")

    def test_sql_rejects_chained_statements(self):
        """Multiple chained statements are rejected."""
        with self.assertRaises(SecurityValidationError):
            validate_and_sanitize_sql("SELECT 1; DROP TABLE inventory;")

    def test_sql_rejects_unauthorized_tables(self):
        """Access to sqlite_master or non-whitelisted tables is rejected."""
        with self.assertRaises(SecurityValidationError):
            validate_and_sanitize_sql("SELECT * FROM sqlite_master")

    def test_readonly_cursor_engine_enforcement(self):
        """Physical DuckDB read-only connection rejects writes at driver level."""
        import duckdb
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from src.config import settings
        from src.db.duckdb_client import get_duckdb_conn, reset_duckdb_pool

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "test_ro.duckdb"
            reset_duckdb_pool()
            with patch.object(settings, "DUCKDB_PATH", tmp_db):
                with get_duckdb_conn(read_only=False) as wconn:
                    wconn.execute("CREATE TABLE sample_tbl (id INT)")
                with get_duckdb_conn(read_only=True) as rconn:
                    with self.assertRaises(duckdb.InvalidInputException):
                        rconn.execute("CREATE TABLE test_hack (id INT)")
                reset_duckdb_pool()

    def test_post_retrieval_negative_metric_raises(self):
        """Negative stock or price raises DataIntegrityValidationError."""
        corrupted_rows = [
            {"Product_ID": "PRD-001", "Product_Name": "Mouse", "Current_Stock": -5, "Selling_Price_INR": 500}
        ]
        with self.assertRaises(DataIntegrityValidationError):
            validate_retrieved_rows(
                corrupted_rows,
                template_name="test_template",
                non_negative_keys=["Current_Stock", "Selling_Price_INR"]
            )

    def test_post_retrieval_missing_key_raises(self):
        """Missing required key raises DataIntegrityValidationError."""
        incomplete_rows = [
            {"Product_ID": "PRD-001", "Current_Stock": 10}  # Missing Product_Name
        ]
        with self.assertRaises(DataIntegrityValidationError):
            validate_retrieved_rows(
                incomplete_rows,
                template_name="test_template",
                required_keys=["Product_ID", "Product_Name", "Current_Stock"]
            )

    def test_post_retrieval_valid_rows_pass(self):
        """Valid rows pass through post-retrieval validation cleanly."""
        valid_rows = [
            {"Product_ID": "PRD-001", "Product_Name": "Mouse", "Current_Stock": 10, "Selling_Price_INR": 799.0}
        ]
        result = validate_retrieved_rows(
            valid_rows,
            template_name="test_template",
            required_keys=["Product_ID", "Product_Name", "Current_Stock"],
            non_negative_keys=["Current_Stock", "Selling_Price_INR"]
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["Product_ID"], "PRD-001")

    def test_sanitize_nan_and_none_values(self):
        """None in optional numeric keys becomes 0.0, string None becomes 'N/A'."""
        import math
        rows_with_nulls = [
            {
                "Product_ID": "PRD-001",
                "Product_Name": "Mouse",
                "Current_Stock": 10,
                "Selling_Price_INR": 799.0,
                "Discount_Percent": None,
                "Notes": None,
                "profit_inr": float("nan")
            }
        ]
        sanitized = validate_retrieved_rows(
            rows_with_nulls,
            template_name="test_nulls",
            required_keys=["Product_ID", "Current_Stock"]
        )
        self.assertEqual(sanitized[0]["Discount_Percent"], 0.0)
        self.assertEqual(sanitized[0]["profit_inr"], 0.0)
        self.assertEqual(sanitized[0]["Notes"], "N/A")

    def test_dynamic_sql_zero_rows_message(self):
        """Dynamic queries with 0 matching records report clear semantic message."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from src.config import settings
        from src.db.duckdb_client import get_duckdb_conn, reset_duckdb_pool

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "test_zero.duckdb"
            reset_duckdb_pool()
            with patch.object(settings, "DUCKDB_PATH", tmp_db):
                with get_duckdb_conn(read_only=False) as wconn:
                    wconn.execute("CREATE TABLE test_inventory (current_stock INT)")
                    wconn.execute("INSERT INTO test_inventory VALUES (10)")
                result = execute_duckdb_query.invoke({"sql_query": "SELECT * FROM test_inventory WHERE current_stock > 999999"})
                reset_duckdb_pool()
        self.assertIn("0 matching records", result)

    def test_dynamic_sql_context_budget_truncation(self):
        """Large payloads exceeding character budget are cleanly capped."""
        from src.db.validation import validate_and_sanitize_dynamic_result
        large_rows = [{"col_a": f"value_number_{i}" * 5} for i in range(100)]
        result = validate_and_sanitize_dynamic_result(large_rows, max_chars=300)
        self.assertIn("additional rows truncated to preserve context budget", result)

if __name__ == "__main__":
    unittest.main()
