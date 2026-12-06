import io
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.api.routes import app
from src.db.duckdb_client import get_duckdb_conn, list_duckdb_tables
from src.db.ingest import ingest_all_excel_files_to_duckdb

class TestExcelUploadAndDiscovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.test_excel_path = settings.DATA_DIR / "test_supplier_upload.xlsx"

        # Create a sample dirty excel workbook with currency and empty banners
        with pd.ExcelWriter(str(cls.test_excel_path), engine="openpyxl") as writer:
            raw_data = [
                ["SUPPLIER CONFIDENTIAL AUDIT 2026", None, None, None],
                ["supplier_id", "supplier_name", "annual_spend", "discount_rate"],
                ["SUP-001", "Apex Logistics", "$12,500.00", "15%"],
                ["SUP-002", "Zenith Corp", "₹45,000.50", "10%"],
                ["SUP-003", "Prime Global", "€8,200.00", "5%"]
            ]
            df = pd.DataFrame(raw_data)
            df.to_excel(writer, sheet_name="Suppliers", header=False, index=False)

    @classmethod
    def tearDownClass(cls):
        # Clean up temporary test file
        if cls.test_excel_path.exists():
            try:
                os.remove(str(cls.test_excel_path))
            except Exception:
                pass

    @patch("src.db.excel_vector_engine.index_table_free_text_columns", return_value=1)
    def test_01_auto_discovery_scanner(self, mock_vector_idx):
        """Tests that ingest_all_excel_files_to_duckdb scans and ingests all .xlsx in DATA_DIR."""
        summaries = ingest_all_excel_files_to_duckdb()
        self.assertGreater(len(summaries), 0)
        table_names = [s["table_name"] for s in summaries]
        self.assertTrue(any("test_supplier_upload_suppliers" in t for t in table_names))

    @patch("src.db.excel_vector_engine.index_table_free_text_columns", return_value=1)
    def test_02_upload_endpoint_valid_excel(self, mock_vector_idx):
        """Tests POST /upload/excel endpoint with a valid Excel file and verifies dirty column coercion."""
        # Create an in-memory Excel file to upload
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df = pd.DataFrame({
                "branch_code": ["BR-101", "BR-102", "BR-103"],
                "city": ["Mumbai", "Bengaluru", "Delhi"],
                "target_revenue": ["₹1,500,000", "₹2,200,000", "₹1,800,000"],
                "growth_pct": ["12.5%", "18.0%", "15.2%"]
            })
            df.to_excel(writer, sheet_name="BranchTargets", index=False)
        output.seek(0)

        response = self.client.post(
            "/upload/excel",
            files={"file": ("branch_performance_upload.xlsx", output.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
        )
        self.assertEqual(response.status_code, 200, f"Upload failed: {response.text}")
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["filename"], "branch_performance_upload.xlsx")
        self.assertEqual(data["sheet_count"], 1)
        expected_table = "branch_performance_upload_branchtargets"
        self.assertIn(expected_table, data["tables_created"])

        # Verify DuckDB SQL arithmetic on auto-coerced currency and percentage columns
        with get_duckdb_conn(read_only=True) as conn:
            row = conn.execute(f"SELECT SUM(target_revenue), AVG(growth_pct) FROM {expected_table}").fetchone()
            self.assertIsNotNone(row)
            # Sum of 1.5M + 2.2M + 1.8M = 5.5M (5500000.0)
            self.assertAlmostEqual(row[0], 5500000.0, places=1)
            # Avg of 0.125 + 0.18 + 0.152 = 0.152333
            self.assertAlmostEqual(row[1], 0.152333, places=3)

        # Cleanup uploaded file from DATA_DIR
        uploaded_file = settings.DATA_DIR / "branch_performance_upload.xlsx"
        if uploaded_file.exists():
            try:
                os.remove(str(uploaded_file))
            except Exception:
                pass

    def test_03_upload_endpoint_invalid_file(self):
        """Tests POST /upload/excel rejects non-excel files with 400 Bad Request."""
        fake_file = io.BytesIO(b"name,score\nAlice,100\nBob,90\n")
        response = self.client.post(
            "/upload/excel",
            files={"file": ("report.csv", fake_file.getvalue(), "text/csv")}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid file type", response.json()["detail"])

if __name__ == "__main__":
    unittest.main()
