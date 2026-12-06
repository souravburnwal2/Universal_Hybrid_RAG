"""
Universal PDF Preprocessing, Classification & Extraction Engine.
Implements the lean PyMuPDF (fitz) + RapidOCR architecture.

Core Capabilities:
1. Two-Step Page Intent & Classification:
   - Digital Text (len >= 50, no tables)
   - Digital Table (len >= 50, vector tables detected via page.find_tables())
   - Scanned OCR (len < 50 AND embedded raster image present)
   - Digital Title / Sparse Page (len < 50 AND NO raster image)
2. Native PyMuPDF Table Extraction:
   - Extracts tables into clean Markdown (| Col1 | Col2 |)
   - Filters out text within table bounding boxes to avoid duplicate garbled text
3. High-Resolution In-Memory OCR Fallback:
   - Renders scanned pages to 300 DPI in-memory pixmaps (zero disk temporary files)
   - Runs RapidOCR (ONNX Runtime)
   - Spatially clusters and sorts bounding boxes by (Y, X) to preserve reading order
4. Structured Pydantic Output:
   - Returns typed ExtractedPage and ExtractedPdfDocument models ready for downstream chunking.
"""

import io
import re
from enum import Enum
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from PIL import Image
import pymupdf as fitz
import duckdb
from pydantic import BaseModel, Field

from src.config import settings
from src.core.logging import logger
from src.db.duckdb_client import get_duckdb_conn
from src.db.chroma_client import get_handbook_collection
from src.agent.pii_engine import redact_document_pii

# Lazy-loaded RapidOCR singleton
_rapid_ocr_instance = None

def get_ocr_engine():
    """Lazily initializes the RapidOCR engine upon encountering the first scanned page."""
    global _rapid_ocr_instance
    if _rapid_ocr_instance is None:
        logger.info("[PDFEngine] Initializing RapidOCR ONNX engine...")
        from rapidocr_onnxruntime import RapidOCR
        _rapid_ocr_instance = RapidOCR()
        logger.info("[PDFEngine] RapidOCR ONNX engine initialized.")
    return _rapid_ocr_instance

# =====================================================================
# Pydantic Schemas for Preprocessing & Extraction
# =====================================================================

class PageClassification(str, Enum):
    DIGITAL_TEXT = "digital_text"
    DIGITAL_TABLE = "digital_table"
    SCANNED_OCR = "scanned_ocr"
    DIGITAL_SPARSE = "digital_sparse"  # Cover / title page with minimal words and no raster image
    EMPTY = "empty"

class ExtractedTable(BaseModel):
    table_index: int
    bbox: Tuple[float, float, float, float]
    markdown: str
    row_count: int
    col_count: int

class ExtractedPage(BaseModel):
    page_number: int
    classification: PageClassification
    text: str = Field(description="Unified, clean markdown text of the page with tables inline")
    raw_text_char_count: int
    has_images: bool
    image_count: int
    tables: List[ExtractedTable] = Field(default_factory=list)
    ocr_line_count: Optional[int] = None
    extraction_time_ms: float = 0.0

class ExtractedPdfDocument(BaseModel):
    source_file: str
    file_path: str
    total_pages: int
    doc_title: Optional[str] = None
    doc_author: Optional[str] = None
    pages: List[ExtractedPage] = Field(default_factory=list)
    classification_counts: Dict[str, int] = Field(default_factory=dict)
    has_scanned_pages: bool = False
    has_tables: bool = False
    total_extracted_characters: int = 0

class PdfChunk(BaseModel):
    chunk_name: str = Field(description="Descriptive identifier: <file>_p<page>_<type>_c<seq>")
    source_file: str
    page_number: int
    chunk_type: str = Field(description="Single indicator: 'text', 'table', or 'ocr'")
    section_title: str
    doc_title: str
    text_content: str = Field(description="Enriched content with breadcrumb header prepended")
    raw_content: str = Field(description="Pure excerpt without breadcrumbs")
    char_count: int

# =====================================================================
# Bounding Box Spatial Utilities
# =====================================================================

def bbox_intersection_ratio(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """
    Computes intersection area over area of box_a.
    Used to check if a text block falls inside a table bounding box.
    """
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b

    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)

    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0

    intersection_area = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    return intersection_area / area_a

def sort_ocr_boxes_spatially(ocr_results: List[Any], line_grouping_tol: float = 12.0) -> str:
    """
    Sorts 2D OCR bounding boxes into human reading order (top-to-bottom, left-to-right).
    Groups items within vertical line_grouping_tol into the same line.
    """
    if not ocr_results:
        return ""

    # Each result is: [ [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], text_str, confidence ]
    items = []
    for item in ocr_results:
        poly, text, conf = item
        text_str = str(text).strip()
        if not text_str:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        y_center = (y_min + y_max) / 2.0
        items.append({
            "text": text_str,
            "x": x_min,
            "y": y_center,
            "y_min": y_min
        })

    if not items:
        return ""

    # Sort primarily by Y center
    items.sort(key=lambda it: it["y"])

    lines = []
    current_line = []
    current_y = items[0]["y"]

    for it in items:
        if abs(it["y"] - current_y) <= line_grouping_tol:
            current_line.append(it)
        else:
            # Sort current line from left to right by X coordinate
            current_line.sort(key=lambda item: item["x"])
            lines.append(" ".join([item["text"] for item in current_line]))
            current_line = [it]
            current_y = it["y"]

    if current_line:
        current_line.sort(key=lambda item: item["x"])
        lines.append(" ".join([item["text"] for item in current_line]))

    return "\n".join(lines)

# =====================================================================
# Page Preprocessor & Classifier
# =====================================================================

def process_page(page: fitz.Page, page_num: int) -> ExtractedPage:
    """
    Applies the Two-Step Verification and adaptive extraction pipeline to a single PDF page.
    """
    import time
    start_time = time.perf_counter()

    raw_text = page.get_text("text").strip()
    raw_char_count = len(raw_text)
    images = page.get_images(full=True)
    has_images = len(images) > 0
    image_count = len(images)
    drawings = page.get_drawings()
    has_drawings = len(drawings) > 0

    # -----------------------------------------------------------------
    # Step 1 & 2: Two-Step Classification
    # -----------------------------------------------------------------
    if raw_char_count < 50:
        if has_images or has_drawings or raw_char_count == 0:
            # Low/zero digital text AND has visual elements (raster images, vector drawings) -> route to RapidOCR
            classification = PageClassification.SCANNED_OCR
        elif raw_char_count > 0:
            # Low text BUT NO visual elements -> DIGITAL SPARSE (e.g. cover page)
            classification = PageClassification.DIGITAL_SPARSE
        else:
            # Empty page
            classification = PageClassification.EMPTY
    else:
        # Check if tables exist via PyMuPDF vector analyzer
        tabs = page.find_tables()
        if len(tabs.tables) > 0:
            classification = PageClassification.DIGITAL_TABLE
        else:
            classification = PageClassification.DIGITAL_TEXT

    # -----------------------------------------------------------------
    # Extraction Logic based on Classification
    # -----------------------------------------------------------------
    final_text_blocks = []
    extracted_tables = []
    ocr_lines = None

    if classification == PageClassification.SCANNED_OCR:
        visual_type = "raster images" if has_images else ("vector drawings" if has_drawings else "zero text")
        logger.info(f"[PDFEngine] Page {page_num}: Visual content detected ({image_count} img, {len(drawings)} dwg, {raw_char_count} chars; type={visual_type}). Routing to RapidOCR...")
        # Render high-res 300 DPI image in-memory
        pix = page.get_pixmap(dpi=300)
        img_bytes = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_bytes))
        img_np = np.array(img)

        # Run RapidOCR
        ocr_engine = get_ocr_engine()
        ocr_result, _ = ocr_engine(img_np)

        if ocr_result:
            ocr_lines = len(ocr_result)
            page_content = sort_ocr_boxes_spatially(ocr_result)
            final_text_blocks.append(page_content)
            logger.info(f"[PDFEngine] Page {page_num}: RapidOCR successfully extracted {ocr_lines} line(s).")
        else:
            final_text_blocks.append("")
            classification = PageClassification.EMPTY
            logger.info(f"[PDFEngine] Page {page_num}: RapidOCR returned no text (classified as EMPTY).")

    elif classification == PageClassification.DIGITAL_TABLE:
        logger.info(f"[PDFEngine] Page {page_num}: Digital table detected. Extracting structured Markdown...")
        tabs = page.find_tables()
        table_bboxes = []

        # 1. Extract tables to Markdown
        for t_idx, tab in enumerate(tabs):
            tb = tab.bbox  # (x0, y0, x1, y1)
            table_bboxes.append(tb)
            md_str = tab.to_markdown().strip()
            df = tab.extract()
            row_count = len(df) if df else 0
            col_count = len(df[0]) if (df and len(df) > 0) else 0

            extracted_tables.append(ExtractedTable(
                table_index=t_idx + 1,
                bbox=tb,
                markdown=md_str,
                row_count=row_count,
                col_count=col_count
            ))

        # 2. Extract non-table text blocks using bounding box exclusion
        blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, block_type)
        page_elements = []

        for b in blocks:
            # block_type 0 = text, 1 = image
            if b[6] != 0:
                continue
            b_box = (b[0], b[1], b[2], b[3])
            b_text = b[4].strip()
            if not b_text:
                continue

            # If this text block is inside any table, exclude it (prevents duplicate garbled text)
            is_inside_table = any(bbox_intersection_ratio(b_box, tb) >= 0.5 for tb in table_bboxes)
            if not is_inside_table:
                page_elements.append({
                    "type": "text",
                    "y0": b[1],
                    "content": b_text
                })

        # Add the markdown tables as elements with their vertical position y0
        for tab_info in extracted_tables:
            page_elements.append({
                "type": "table",
                "y0": tab_info.bbox[1],
                "content": tab_info.markdown
            })

        # Sort all elements (text blocks & tables) top-to-bottom by y0 coordinate
        page_elements.sort(key=lambda el: el["y0"])
        final_text_blocks = [el["content"] for el in page_elements]

    else:
        # Standard DIGITAL_TEXT, DIGITAL_SPARSE, or EMPTY
        # Extract blocks preserving natural reading layout
        blocks = page.get_text("blocks")
        text_blocks = [b[4].strip() for b in blocks if b[6] == 0 and b[4].strip()]
        final_text_blocks = text_blocks if text_blocks else ([raw_text] if raw_text else [])

    unified_page_text = "\n\n".join(final_text_blocks).strip()
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return ExtractedPage(
        page_number=page_num,
        classification=classification,
        text=unified_page_text,
        raw_text_char_count=raw_char_count,
        has_images=has_images,
        image_count=image_count,
        tables=extracted_tables,
        ocr_line_count=ocr_lines,
        extraction_time_ms=round(elapsed_ms, 2)
    )

# =====================================================================
# Document Preprocessor
# =====================================================================

def preprocess_pdf(file_path: Path | str) -> ExtractedPdfDocument:
    """
    Main entrypoint: Opens any arbitrary PDF, applies two-step verification
    page-by-page, extracts text, tables, and OCR data, and returns a structured ExtractedPdfDocument.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found at: {path}")

    logger.info(f"[PDFEngine] Preprocessing PDF: {path.name}")
    doc = fitz.open(str(path))

    doc_meta = doc.metadata or {}
    doc_title = doc_meta.get("title") or path.stem.replace("_", " ").title()
    doc_author = doc_meta.get("author")

    extracted_pages: List[ExtractedPage] = []
    classification_counts: Dict[str, int] = {}
    has_tables = False
    has_scanned = False
    total_chars = 0

    try:
        for idx in range(len(doc)):
            page_num = idx + 1
            page = doc[idx]
            page_data = process_page(page, page_num)
            extracted_pages.append(page_data)

            # Update document stats
            mode_key = page_data.classification.value
            classification_counts[mode_key] = classification_counts.get(mode_key, 0) + 1

            if page_data.tables:
                has_tables = True
            if page_data.classification == PageClassification.SCANNED_OCR:
                has_scanned = True
            total_chars += len(page_data.text)

    finally:
        doc.close()

    logger.info(
        f"[PDFEngine] Completed {path.name}: {len(extracted_pages)} pages, "
        f"{total_chars} chars, modes={classification_counts}"
    )

    return ExtractedPdfDocument(
        source_file=path.name,
        file_path=str(path.resolve()),
        total_pages=len(extracted_pages),
        doc_title=doc_title,
        doc_author=doc_author,
        pages=extracted_pages,
        classification_counts=classification_counts,
        has_scanned_pages=has_scanned,
        has_tables=has_tables,
        total_extracted_characters=total_chars
    )

# =====================================================================
# Structure-Aware Chunking Engine
# =====================================================================

HEADING_PATTERNS = [
    re.compile(r"^#{1,6}\s+(.+)$"),
    re.compile(r"^(Section\s+\d+(\.\d+)*[:\s].+)$", re.IGNORECASE),
    re.compile(r"^(Article\s+[IVXLCDM\d]+[:\s].+)$", re.IGNORECASE),
    re.compile(r"^(Clause\s+\d+(\.\d+)*[:\s].+)$", re.IGNORECASE),
    re.compile(r"^([A-Z0-9\s,\-\(\)]{4,60})$")
]

BULLET_PATTERN = re.compile(r"^(\s*[-*+•▪◦]|\s*\d+[\.\)]|\s*\([a-zA-Z0-9]+\))\s+")

def detect_heading(line: str) -> Optional[str]:
    """Detects if a string is a section heading or clause title."""
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return None
    for pat in HEADING_PATTERNS:
        m = pat.match(stripped)
        if m:
            h = m.group(1).strip() if m.lastindex else stripped
            return h.lstrip("#").strip()
    return None

def chunk_markdown_table(table_md: str, max_chars: int = 1200) -> List[str]:
    """
    Chunks a Markdown table safely:
    - If total table length <= max_chars, keeps it 100% intact as a single block.
    - If table is large (> max_chars), splits data rows into sub-batches and
      automatically re-attaches the header rows (| Col 1 | Col 2 | + | --- | --- |)
      to every single sub-batch.
    """
    lines = [line.strip() for line in table_md.split("\n") if line.strip()]
    if not lines:
        return []
    if len(table_md) <= max_chars or len(lines) <= 2:
        return [table_md]

    # First two lines are the table header and divider
    header_lines = lines[:2]
    data_rows = lines[2:]
    header_text = "\n".join(header_lines)

    chunks = []
    current_batch = []
    current_len = len(header_text)

    for row in data_rows:
        row_len = len(row) + 1
        if current_len + row_len > max_chars and current_batch:
            chunks.append(header_text + "\n" + "\n".join(current_batch))
            current_batch = [row]
            current_len = len(header_text) + row_len
        else:
            current_batch.append(row)
            current_len += row_len

    if current_batch:
        chunks.append(header_text + "\n" + "\n".join(current_batch))

    return chunks

def split_long_prose(text: str, max_chars: int = 1200, overlap: int = 150) -> List[str]:
    """Splits an oversized prose paragraph at sentence boundaries with sliding overlap."""
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_len = 0

    for s in sentences:
        s_len = len(s) + 1
        if current_len + s_len > max_chars and current_chunk:
            full_chunk = " ".join(current_chunk)
            chunks.append(full_chunk)

            # Keep overlap sentences from end of current chunk
            overlap_sentences = []
            overlap_len = 0
            for prev_s in reversed(current_chunk):
                if overlap_len + len(prev_s) <= overlap:
                    overlap_sentences.insert(0, prev_s)
                    overlap_len += len(prev_s)
                else:
                    break
            current_chunk = overlap_sentences + [s]
            current_len = sum(len(x) + 1 for x in current_chunk)
        else:
            current_chunk.append(s)
            current_len += s_len

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def chunk_document_content(
    doc: ExtractedPdfDocument,
    target_size: int = 1000,
    max_size: int = 1200,
    min_size: int = 250
) -> List[PdfChunk]:
    """
    Applies Structure-Aware Chunking across all pages of an ExtractedPdfDocument:
    1. Preserves Markdown tables intact (or with repeated headers if > max_size).
    2. Keeps bullet points bound to their parent introductory sentence.
    3. Respects section boundaries (#, Section X, Clause Y).
    4. Enforces the Universal Safe Envelope (floor: min_size, ceiling: max_size).
    5. Injects Breadcrumb Context: [Document: X | Section: Y | Page: Z].
    6. Uses clean metadata with human-readable chunk_name and single chunk_type.
    """
    file_stem = re.sub(r'[^a-zA-Z0-9_]', '_', Path(doc.source_file).stem).lower()
    doc_title = doc.doc_title or doc.source_file
    all_chunks: List[PdfChunk] = []

    current_section = doc_title
    chunk_sequence = 1

    for page in doc.pages:
        page_num = page.page_number
        is_scanned_page = (page.classification == PageClassification.SCANNED_OCR)
        page_text = page.text.strip()
        if not page_text:
            continue

        # Split page content into double-newline separated blocks
        raw_blocks = page_text.split("\n\n")
        prose_accumulator = []
        acc_len = 0

        def flush_prose_accumulator():
            nonlocal prose_accumulator, acc_len, chunk_sequence
            if not prose_accumulator:
                return
            combined_text = "\n\n".join(prose_accumulator).strip()
            prose_accumulator = []
            acc_len = 0
            if not combined_text:
                return

            # If combined prose is too long, split on sentence boundaries
            prose_slices = split_long_prose(combined_text, max_chars=max_size, overlap=150)
            for s_idx, slice_text in enumerate(prose_slices):
                c_type = "ocr" if is_scanned_page else "text"
                c_name = f"{file_stem}_p{page_num}_{c_type}_c{chunk_sequence}"
                breadcrumb = f"[Document: {doc.source_file} | Section: {current_section} | Page: {page_num}]\n{slice_text}"

                all_chunks.append(PdfChunk(
                    chunk_name=c_name,
                    source_file=doc.source_file,
                    page_number=page_num,
                    chunk_type=c_type,
                    section_title=current_section,
                    doc_title=doc_title,
                    text_content=breadcrumb,
                    raw_content=slice_text,
                    char_count=len(slice_text)
                ))
                chunk_sequence += 1

        for block in raw_blocks:
            stripped_block = block.strip()
            if not stripped_block:
                continue

            # ---------------------------------------------------------
            # Case 1: Block is a Markdown Table (| Col 1 | Col 2 |)
            # ---------------------------------------------------------
            first_line = stripped_block.split("\n")[0].strip()
            if first_line.startswith("|") and first_line.endswith("|"):
                # Flush any pending prose text before the table
                flush_prose_accumulator()

                # Process table through table chunker
                table_slices = chunk_markdown_table(stripped_block, max_chars=max_size)
                for t_slice in table_slices:
                    c_name = f"{file_stem}_p{page_num}_table_c{chunk_sequence}"
                    breadcrumb = f"[Document: {doc.source_file} | Section: {current_section} | Page: {page_num}]\n{t_slice}"

                    all_chunks.append(PdfChunk(
                        chunk_name=c_name,
                        source_file=doc.source_file,
                        page_number=page_num,
                        chunk_type="table",
                        section_title=current_section,
                        doc_title=doc_title,
                        text_content=breadcrumb,
                        raw_content=t_slice,
                        char_count=len(t_slice)
                    ))
                    chunk_sequence += 1
                continue

            # ---------------------------------------------------------
            # Case 2: Block is a Heading or Clause Title
            # ---------------------------------------------------------
            detected_h = detect_heading(stripped_block)
            if detected_h:
                # Flush previous section prose before switching section title
                flush_prose_accumulator()
                current_section = detected_h
                # Add heading to accumulator
                prose_accumulator.append(f"### {detected_h}")
                acc_len += len(detected_h) + 4
                continue

            # ---------------------------------------------------------
            # Case 3: Block is Prose / Bullet Lists
            # ---------------------------------------------------------
            block_len = len(stripped_block)
            if acc_len + block_len + 2 <= target_size:
                prose_accumulator.append(stripped_block)
                acc_len += block_len + 2
            else:
                # If current accumulator meets minimum floor, flush it
                if acc_len >= min_size:
                    flush_prose_accumulator()
                    prose_accumulator = [stripped_block]
                    acc_len = block_len
                else:
                    # Below floor: keep accumulating up to max_size
                    prose_accumulator.append(stripped_block)
                    acc_len += block_len + 2
                    if acc_len >= max_size:
                        flush_prose_accumulator()

        # Flush any remaining prose on the page
        flush_prose_accumulator()

    logger.info(f"[PDFEngine] Generated {len(all_chunks)} structure-aware chunk(s) for {doc.source_file}")
    return all_chunks

# =====================================================================
# DuckDB Document Catalog & ChromaDB Storage
# =====================================================================

def init_pdf_catalog(conn: duckdb.DuckDBPyConnection) -> None:
    """Initializes the persistent _pdf_catalog metadata table in DuckDB."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS _pdf_catalog (
            doc_id VARCHAR PRIMARY KEY,
            source_file VARCHAR,
            doc_title VARCHAR,
            page_count INTEGER,
            has_tables BOOLEAN,
            has_ocr BOOLEAN,
            total_chunks INTEGER,
            summary_overview TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

def register_pdf_in_catalog(
    conn: duckdb.DuckDBPyConnection,
    doc: ExtractedPdfDocument,
    total_chunks: int,
    summary_overview: str
) -> None:
    """Upserts document-level metadata into DuckDB _pdf_catalog."""
    init_pdf_catalog(conn)
    doc_id = re.sub(r'[^a-zA-Z0-9_]', '_', Path(doc.source_file).stem).lower()

    conn.execute("""
        INSERT OR REPLACE INTO _pdf_catalog
        (doc_id, source_file, doc_title, page_count, has_tables, has_ocr, total_chunks, summary_overview)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        doc_id,
        doc.source_file,
        doc.doc_title or doc.source_file,
        doc.total_pages,
        doc.has_tables,
        doc.has_scanned_pages,
        total_chunks,
        summary_overview
    ))
    logger.info(f"[PDFEngine] Registered '{doc.source_file}' in DuckDB _pdf_catalog ({total_chunks} chunks).")

def get_all_pdf_summaries() -> List[Dict[str, Any]]:
    """Retrieves all registered PDF document summaries from DuckDB _pdf_catalog."""
    if not settings.DUCKDB_PATH.exists():
        return []
    try:
        with get_duckdb_conn(read_only=True) as conn:
            # Check if table exists before querying in read-only mode
            exists = conn.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_name = '_pdf_catalog'"
            ).fetchone()[0]
            if not exists:
                return []
            rows = conn.execute("""
                SELECT doc_id, source_file, doc_title, page_count, has_tables, has_ocr, total_chunks, summary_overview
                FROM _pdf_catalog
                ORDER BY source_file ASC
            """).fetchall()

            return [
                {
                    "doc_id": r[0],
                    "source_file": r[1],
                    "doc_title": r[2],
                    "page_count": r[3],
                    "has_tables": bool(r[4]),
                    "has_ocr": bool(r[5]),
                    "total_chunks": r[6],
                    "summary_overview": r[7]
                }
                for r in rows
            ]
    except Exception as e:
        logger.warning(f"[PDFEngine] Error reading _pdf_catalog: {e}")
        return []

def get_pdf_catalog_context_for_prompt() -> str:
    """
    Returns a clean, compact markdown block of all registered PDF documents
    designed to be injected directly into the LLM system prompt / schema linker.
    """
    summaries = get_all_pdf_summaries()
    if not summaries:
        return "No PDF policy or handbook documents currently registered."

    blocks = ["PDF DOCUMENTS CATALOG (Policy Handbooks & Agreements Available):"]
    for s in summaries:
        table_flag = " [Contains Tables/Matrices]" if s["has_tables"] else ""
        ocr_flag = " [Scanned Document]" if s["has_ocr"] else ""
        overview = f": {s['summary_overview']}" if s["summary_overview"] else ""
        blocks.append(f"- **{s['source_file']}** ({s['page_count']} pages, {s['total_chunks']} chunks){table_flag}{ocr_flag}{overview}")

    return "\n".join(blocks)

def ingest_arbitrary_pdf(file_path: Path | str, reset_existing: bool = True) -> Dict[str, Any]:
    """
    Universal PDF Ingestion Pipeline:
    1. Preprocesses and classifies all pages using PyMuPDF & RapidOCR.
    2. Performs structure-aware chunking (atomic tables, breadcrumbs, safe envelope).
    3. Upserts chunks and metadata into ChromaDB handbook collection.
    4. Registers document-level metadata into DuckDB _pdf_catalog.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found at: {path}")

    logger.info(f"[PDFEngine] Ingesting arbitrary PDF: {path.name}")

    # 1. Preprocess & extract
    extracted_doc = preprocess_pdf(path)

    # 2. Chunk with structure awareness
    chunks = chunk_document_content(extracted_doc)

    if not chunks:
        logger.warning(f"[PDFEngine] Document {path.name} produced 0 chunks. Skipping indexing.")
        return {
            "source_file": path.name,
            "total_pages": extracted_doc.total_pages,
            "total_chunks": 0,
            "success": False
        }

    # 3. Index into ChromaDB
    collection = get_handbook_collection()

    if reset_existing:
        try:
            collection.delete(where={"source_file": path.name})
            logger.info(f"[PDFEngine] Cleared existing ChromaDB chunks for {path.name}")
        except Exception as e:
            logger.debug(f"[PDFEngine] Notice during ChromaDB cleanup for {path.name}: {e}")

    ids = [c.chunk_name for c in chunks]
    documents = [redact_document_pii(c.text_content) for c in chunks]
    metadatas = [
        {
            "chunk_name": c.chunk_name,
            "source_file": c.source_file,
            "page_number": c.page_number,
            "chunk_type": c.chunk_type,
            "section_title": c.section_title,
            "doc_title": c.doc_title
        }
        for c in chunks
    ]

    # Batch upsert in increments of 100
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.upsert(
            ids=ids[i:i + batch_size],
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size]
        )

    logger.info(f"[PDFEngine] Indexed {len(chunks)} chunk(s) into ChromaDB for {path.name}.")

    # 4. Generate overview and register in DuckDB _pdf_catalog
    preview_parts = [p.text[:150] for p in extracted_doc.pages[:2] if p.text.strip()]
    summary_overview = " | ".join(preview_parts).replace("\n", " ").strip()
    if len(summary_overview) > 250:
        summary_overview = summary_overview[:247] + "..."

    with get_duckdb_conn(read_only=False) as conn:
        register_pdf_in_catalog(
            conn=conn,
            doc=extracted_doc,
            total_chunks=len(chunks),
            summary_overview=summary_overview
        )

    return {
        "success": True,
        "source_file": path.name,
        "doc_title": extracted_doc.doc_title,
        "total_pages": extracted_doc.total_pages,
        "total_chunks": len(chunks),
        "has_tables": extracted_doc.has_tables,
        "has_scanned_pages": extracted_doc.has_scanned_pages,
        "classification_counts": extracted_doc.classification_counts
    }


