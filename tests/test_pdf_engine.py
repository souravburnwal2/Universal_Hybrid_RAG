import io
import os
import sys
import unittest
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import pymupdf as fitz
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.api.routes import app
from src.db.pdf_engine import (
    preprocess_pdf,
    process_page,
    chunk_document_content,
    chunk_markdown_table,
    ingest_arbitrary_pdf,
    get_all_pdf_summaries,
    get_pdf_catalog_context_for_prompt,
    PageClassification,
    ExtractedPdfDocument,
    ExtractedPage,
    PdfChunk
)
from src.tools.chroma_tools import search_policy_handbook

class TestPdfEnginePreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.test_dir = settings.DATA_DIR / "test_pdf_temp"
        cls.test_dir.mkdir(parents=True, exist_ok=True)

        # -------------------------------------------------------------
        # 1. Create a Synthetic Multi-Mode Test PDF:
        # Page 1: Digital Text
        # Page 2: Digital Table
        # Page 3: Digital Sparse (Cover/Title Page, < 50 chars, no images)
        # Page 4: Scanned Image Page (0 digital text, full-page raster image)
        # -------------------------------------------------------------
        cls.synthetic_pdf_path = cls.test_dir / "synthetic_test_doc.pdf"
        doc = fitz.open()

        # Page 1: Digital Text
        p1 = doc.new_page()
        p1.insert_text(
            (50, 72),
            "BrightCart Retail Operations Standard Operating Procedure.\n\n"
            "Section 1: General Policy\n"
            "All inventory discrepancies must be logged within 24 hours of discovery. "
            "Managers are responsible for auditing high-shrinkage departments weekly.",
            fontsize=12
        )

        # Page 2: Digital Table (Draw bordered grid and text)
        p2 = doc.new_page()
        p2.insert_text((50, 50), "Section 2: Discount Approval Matrix", fontsize=14)
        # Draw a table grid with vector rectangles
        # Header row
        p2.draw_rect(fitz.Rect(50, 80, 200, 110), fill=None, color=(0, 0, 0))
        p2.draw_rect(fitz.Rect(200, 80, 350, 110), fill=None, color=(0, 0, 0))
        p2.insert_text((60, 100), "Role", fontsize=11)
        p2.insert_text((210, 100), "Max Discount Allowed", fontsize=11)
        # Row 1
        p2.draw_rect(fitz.Rect(50, 110, 200, 140), fill=None, color=(0, 0, 0))
        p2.draw_rect(fitz.Rect(200, 110, 350, 140), fill=None, color=(0, 0, 0))
        p2.insert_text((60, 130), "Store Associate", fontsize=11)
        p2.insert_text((210, 130), "5% with Manager Approval", fontsize=11)
        # Row 2
        p2.draw_rect(fitz.Rect(50, 140, 200, 170), fill=None, color=(0, 0, 0))
        p2.draw_rect(fitz.Rect(200, 140, 350, 170), fill=None, color=(0, 0, 0))
        p2.insert_text((60, 160), "Store Manager", fontsize=11)
        p2.insert_text((210, 160), "Up to 25%", fontsize=11)

        # Page 3: Digital Sparse (Cover Page with 25 characters, NO images)
        p3 = doc.new_page()
        p3.insert_text((150, 350), "BrightCart Policy 2026", fontsize=24)

        # Page 4: Scanned Page (Pure raster image, zero digital text font streams)
        p4 = doc.new_page()
        img = Image.new("RGB", (600, 800), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((50, 100), "CONFIDENTIAL SCANNED MEMORANDUM", fill=(0, 0, 0))
        draw.text((50, 150), "Subject: Emergency Supply Chain Protocol", fill=(0, 0, 0))
        draw.text((50, 200), "All deliveries must verify seal integrity upon dock arrival.", fill=(0, 0, 0))

        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")
        p4.insert_image(fitz.Rect(0, 0, 595, 842), stream=img_bytes.getvalue())

        doc.save(str(cls.synthetic_pdf_path))
        doc.close()

    @classmethod
    def tearDownClass(cls):
        # Cleanup temporary files
        if cls.synthetic_pdf_path.exists():
            try:
                os.remove(str(cls.synthetic_pdf_path))
                os.rmdir(str(cls.test_dir))
            except Exception:
                pass
        try:
            with get_duckdb_conn(read_only=False) as conn:
                conn.execute("DELETE FROM _pdf_catalog WHERE doc_id IN ('synthetic_test_doc', 'uploaded_policy_doc')")
        except Exception:
            pass
        try:
            from src.db.chroma_client import get_handbook_collection
            col = get_handbook_collection()
            col.delete(where={"source_file": "synthetic_test_doc.pdf"})
            col.delete(where={"source_file": "uploaded_policy_doc.pdf"})
        except Exception:
            pass

    def test_01_existing_handbook_preprocessing(self):
        """Tests preprocessing on the existing real-world handbook PDF."""
        handbook_path = settings.DATA_DIR / "retail_business_handbook.pdf"
        if not handbook_path.exists():
            self.skipTest(f"Handbook not found at {handbook_path}")

        extracted_doc = preprocess_pdf(handbook_path)
        self.assertEqual(extracted_doc.total_pages, 3)
        self.assertGreater(extracted_doc.total_extracted_characters, 5000)

        # Check page 1 classification
        p1 = extracted_doc.pages[0]
        self.assertEqual(p1.classification, PageClassification.DIGITAL_TEXT)
        self.assertIn("BrightCart Retail", p1.text)
        self.assertGreater(p1.raw_text_char_count, 1000)

    def test_02_synthetic_two_step_intent_classification(self):
        """Tests the two-step classification across digital text, table, sparse, and scanned OCR pages."""
        extracted_doc = preprocess_pdf(self.synthetic_pdf_path)
        self.assertEqual(extracted_doc.total_pages, 4)

        pages = extracted_doc.pages

        # --- Page 1: Digital Text ---
        self.assertEqual(pages[0].classification, PageClassification.DIGITAL_TEXT)
        self.assertIn("Standard Operating Procedure", pages[0].text)
        self.assertFalse(pages[0].has_images)

        # --- Page 2: Digital Table ---
        self.assertEqual(pages[1].classification, PageClassification.DIGITAL_TABLE)
        self.assertGreater(len(pages[1].tables), 0)
        table_md = pages[1].tables[0].markdown
        self.assertIn("|", table_md)
        self.assertIn("Role", table_md)
        self.assertIn("Max Discount Allowed", table_md)
        self.assertIn("Store Associate", table_md)

        # --- Page 3: Digital Sparse (Cover Page, < 50 chars, no images) ---
        self.assertEqual(pages[2].classification, PageClassification.DIGITAL_SPARSE)
        self.assertIn("BrightCart Policy 2026", pages[2].text)
        self.assertFalse(pages[2].has_images)
        self.assertIsNone(pages[2].ocr_line_count)

        # --- Page 4: Scanned Page (Pure image, 0 text -> RapidOCR) ---
        self.assertEqual(pages[3].classification, PageClassification.SCANNED_OCR)
        self.assertTrue(pages[3].has_images)
        self.assertIsNotNone(pages[3].ocr_line_count)
        self.assertGreater(pages[3].ocr_line_count, 0)
        self.assertIn("MEMORANDUM", pages[3].text.upper())
        self.assertIn("SUPPLY CHAIN", pages[3].text.upper())

    def test_03_table_text_deduplication(self):
        """Verifies that text inside tables is not duplicated in the surrounding text stream."""
        extracted_doc = preprocess_pdf(self.synthetic_pdf_path)
        p2_text = extracted_doc.pages[1].text

        self.assertIn("|Role|Max Discount Allowed|", p2_text)
        occurrences = p2_text.count("Store Associate")
        self.assertEqual(occurrences, 1, "Table text should not be duplicated in plain text stream")

    def test_04_structure_aware_chunking(self):
        """Verifies chunking preserves atomic tables, applies breadcrumbs, and uses chunk_name."""
        extracted_doc = preprocess_pdf(self.synthetic_pdf_path)
        chunks = chunk_document_content(extracted_doc)
        self.assertGreater(len(chunks), 0)

        chunk_types = [c.chunk_type for c in chunks]
        self.assertIn("text", chunk_types)
        self.assertIn("table", chunk_types)
        self.assertIn("ocr", chunk_types)

        # Verify breadcrumb format in text_content
        for c in chunks:
            self.assertTrue(c.text_content.startswith(f"[Document: {extracted_doc.source_file}"))
            self.assertIn(f"Page: {c.page_number}", c.text_content)
            # Verify descriptive chunk_name convention
            self.assertTrue(c.chunk_name.startswith("synthetic_test_doc_p"))
            self.assertIn(f"_{c.chunk_type}_c", c.chunk_name)

    def test_05_large_table_header_repetition(self):
        """Verifies that large tables (> max_chars) are sliced into batches with repeated header rows."""
        table_lines = [
            "| Item ID | Description | Quantity | Price | Status |",
            "| --- | --- | --- | --- | --- |"
        ]
        for i in range(1, 41):
            table_lines.append(f"| ITM-{i:03d} | High Performance Widget {i} | {i * 5} | ${i * 12}.50 | Active |")
        large_table = "\n".join(table_lines)

        slices = chunk_markdown_table(large_table, max_chars=500)
        self.assertGreater(len(slices), 1)

        # Every slice must have the header row and divider
        for s in slices:
            lines = s.strip().split("\n")
            self.assertIn("Item ID", lines[0])
            self.assertIn("---", lines[1])
            self.assertGreater(len(lines), 2)

    def test_06_pdf_catalog_context(self):
        """Verifies DuckDB _pdf_catalog registration and prompt context output."""
        # Ingest the test document
        res = ingest_arbitrary_pdf(self.synthetic_pdf_path)
        self.assertTrue(res["success"])
        self.assertEqual(res["total_pages"], 4)
        self.assertTrue(res["has_tables"])
        self.assertTrue(res["has_scanned_pages"])

        summaries = get_all_pdf_summaries()
        self.assertGreater(len(summaries), 0)
        source_files = [s["source_file"] for s in summaries]
        self.assertIn("synthetic_test_doc.pdf", source_files)

        prompt_ctx = get_pdf_catalog_context_for_prompt()
        self.assertIn("PDF DOCUMENTS CATALOG", prompt_ctx)
        self.assertIn("synthetic_test_doc.pdf", prompt_ctx)

    def test_07_upload_pdf_endpoint(self):
        """Tests the POST /upload/pdf endpoint with a valid PDF and invalid non-PDF file."""
        with open(self.synthetic_pdf_path, "rb") as f:
            pdf_bytes = f.read()

        # Valid PDF upload
        resp = self.client.post(
            "/upload/pdf",
            files={"file": ("uploaded_policy_doc.pdf", pdf_bytes, "application/pdf")}
        )
        self.assertEqual(resp.status_code, 200, f"Upload failed: {resp.text}")
        data = resp.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["source_file"], "uploaded_policy_doc.pdf")
        self.assertEqual(data["total_pages"], 4)
        self.assertTrue(data["has_tables"])
        self.assertTrue(data["has_scanned_pages"])

        # Invalid file upload (e.g. .txt)
        bad_resp = self.client.post(
            "/upload/pdf",
            files={"file": ("invalid_notes.txt", b"plain text", "text/plain")}
        )
        self.assertEqual(bad_resp.status_code, 400)
        self.assertIn("Invalid file type", bad_resp.json()["detail"])

        # Cleanup uploaded file from DATA_DIR
        uploaded_file = settings.DATA_DIR / "uploaded_policy_doc.pdf"
        if uploaded_file.exists():
            try:
                os.remove(str(uploaded_file))
            except Exception:
                pass

if __name__ == "__main__":
    unittest.main()
