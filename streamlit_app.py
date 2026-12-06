import os
import sys
import json
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.config import settings
from src.core.logging import logger
from src.agent.graph import get_agent
from src.db.duckdb_client import is_duckdb_ready, is_duckdb_catalog_ready
from src.db.chroma_client import is_chroma_ready, get_handbook_collection
from src.db.excel_engine import (
    get_all_table_summaries,
    ingest_arbitrary_excel_to_duckdb
)
from src.db.pdf_engine import (
    get_all_pdf_summaries,
    ingest_arbitrary_pdf
)
from src.db.ingest import ensure_data_ready

# =====================================================================
# Streamlit Page Configuration
# =====================================================================
st.set_page_config(
    page_title="Enterprise Data & Policy Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .badge-card {
        padding: 0.8rem 1rem;
        background: #F8FAFC;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
        margin-bottom: 0.6rem;
    }
    .metric-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .recommendation-pill {
        background-color: #EFF6FF;
        border-left: 4px solid #3B82F6;
        padding: 0.6rem 0.8rem;
        margin: 0.3rem 0;
        border-radius: 4px;
        font-size: 0.95rem;
        color: #1E40AF;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to render responsive Mermaid diagrams
def render_mermaid(diagram_code: str, height: int = 420):
    html_code = f"""
    <!DOCTYPE html>
    <html>
      <head>
        <script type="module">
          import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
          mermaid.initialize({{
            startOnLoad: true,
            theme: 'neutral',
            securityLevel: 'loose',
            flowchart: {{
              useMaxWidth: true,
              htmlLabels: true,
              curve: 'basis'
            }}
          }});
        </script>
        <style>
          body {{
            margin: 0;
            padding: 10px;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: transparent;
            display: flex;
            justify-content: center;
          }}
          .mermaid {{
            width: 100%;
            display: flex;
            justify-content: center;
          }}
        </style>
      </head>
      <body>
        <div class="mermaid">
          {diagram_code}
        </div>
      </body>
    </html>
    """
    components.html(html_code, height=height, scrolling=True)

# =====================================================================
# State Initialization
# =====================================================================
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = []

# Ensure underlying DBs are ready on initial load
if "data_checked" not in st.session_state:
    try:
        ensure_data_ready()
        st.session_state.data_checked = True
    except Exception as e:
        logger.warning(f"[UI] Initial data check warning: {e}")

agent = get_agent()

# =====================================================================
# Sidebar: System Health & File Uploaders
# =====================================================================
with st.sidebar:
    st.markdown("### ⚡ Agent Control Panel")
    st.caption(f"Session Thread: `{st.session_state.thread_id}`")
    st.caption("🟢 **Multi-Turn Checkpointer:** NeonDB PostgreSQL")

    # DB Status Metrics
    duckdb_tables = get_all_table_summaries()
    pdf_docs = get_all_pdf_summaries()
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.metric("SQL Tables", len(duckdb_tables))
    with col_s2:
        st.metric("PDF Documents", len(pdf_docs))

    st.markdown("---")
    st.markdown("#### 📤 Upload Arbitrary Documents")

    if st.session_state.get("upload_status_msg"):
        st.success(st.session_state.pop("upload_status_msg"))
    
    # 1. Excel Uploader
    excel_file = st.file_uploader(
        "Upload Excel (.xlsx, .xls)",
        type=["xlsx", "xls"],
        key="uploader_excel",
        help="Rust-accelerated Calamine parser processes sheets into DuckDB tables and ChromaDB vector index."
    )
    if excel_file is not None and st.button("Process Excel File", use_container_width=True):
        with st.spinner("Ingesting Excel into DuckDB & ChromaDB..."):
            temp_path = settings.DATA_DIR / excel_file.name
            with open(temp_path, "wb") as f:
                f.write(excel_file.getbuffer())
            try:
                summaries = ingest_arbitrary_excel_to_duckdb(temp_path)
                from src.core.s3_client import upload_file_to_s3
                s3_uri = upload_file_to_s3(temp_path, key_prefix="uploads/excel")
                s3_note = f" Archived to `{s3_uri}`." if s3_uri else ""
                st.session_state["upload_status_msg"] = (
                    f"File `{excel_file.name}` uploaded and indexed ({len(summaries)} sheet(s)).{s3_note}"
                )
                st.rerun()
            except Exception as e:
                st.error(f"Excel ingestion error: {e}")

    # 2. PDF Uploader
    pdf_file = st.file_uploader(
        "Upload PDF (.pdf)",
        type=["pdf"],
        key="uploader_pdf",
        help="Universal PDF engine applies PyMuPDF, RapidOCR for scanned pages, and Structure-Aware chunking."
    )
    if pdf_file is not None and st.button("Process PDF File", use_container_width=True):
        with st.spinner("Running PyMuPDF + RapidOCR + Structure-Aware Chunking..."):
            temp_pdf_path = settings.DATA_DIR / pdf_file.name
            with open(temp_pdf_path, "wb") as f:
                f.write(pdf_file.getbuffer())
            try:
                result = ingest_arbitrary_pdf(temp_pdf_path, reset_existing=True)
                if result.get("success"):
                    from src.core.s3_client import upload_file_to_s3
                    s3_uri = upload_file_to_s3(temp_pdf_path, key_prefix="uploads/pdf")
                    s3_note = f" Archived to `{s3_uri}`." if s3_uri else ""
                    st.session_state["upload_status_msg"] = (
                        f"File `{pdf_file.name}` uploaded and indexed ({result.get('total_chunks')} chunk(s) across {result.get('total_pages')} page(s)).{s3_note}"
                    )
                    st.rerun()
                else:
                    st.warning(f"PDF processed with notice: {result}")
            except Exception as e:
                st.error(f"PDF ingestion error: {e}")

    st.markdown("---")
    
    # Registered Tables & Documents Explorer
    with st.expander("📊 Registered SQL Tables"):
        if duckdb_tables:
            for t in duckdb_tables:
                st.markdown(f"**`{t['table_name']}`**")
                st.caption(f"Source: {t['source_file']} | Sheet: {t['sheet_name']} | {t['row_count']} rows")
        else:
            st.caption("No tables registered yet.")

    with st.expander("📄 Registered PDF Catalog"):
        if pdf_docs:
            for p in pdf_docs:
                table_flag = " [Tables]" if p.get("has_tables") else ""
                ocr_flag = " [OCR]" if p.get("has_ocr") else ""
                st.markdown(f"**`{p['source_file']}`**{table_flag}{ocr_flag}")
                st.caption(f"{p['page_count']} pages | {p['total_chunks']} chunks")
        else:
            st.caption("No PDF documents registered yet.")

    st.markdown("---")
    if st.button("🗑️ Reset Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
        st.rerun()

# =====================================================================
# Main Tabs: Chat, Architecture Flows, and Logs
# =====================================================================
st.markdown('<div class="main-header">Enterprise Hybrid Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">LangGraph Agent with Upfront Planning, Rust-powered Excel analytics, and Structure-Aware PDF extraction</div>', unsafe_allow_html=True)

main_tabs = st.tabs([
    "💬 Interactive Agent Chat",
    "🗺️ System Architecture Flows",
    "📜 Diagnostics & Retrieval Logs"
])

# ---------------------------------------------------------------------
# TAB 1: Interactive Agent Chat
# ---------------------------------------------------------------------
with main_tabs[0]:
    # Quick Prompt Chips
    st.markdown("##### 💡 Suggested Questions")
    q_cols = st.columns(3)
    preset_query = None
    with q_cols[0]:
        if st.button("Defective Electronics Return Policy", use_container_width=True):
            preset_query = "What is our customer service policy on returning defective electronics?"
    with q_cols[1]:
        if st.button("Top Products by Revenue & Stock", use_container_width=True):
            preset_query = "Which products had the highest sales revenue and what are their current stock levels?"
    with q_cols[2]:
        if st.button("Hybrid: Discount Return Rules", use_container_width=True):
            preset_query = "Can I return a Power Bank if it was purchased on discount, and who approves discounts above 10%?"

    # Display past conversation history
    for msg in st.session_state.messages:
        role = msg["role"]
        content = msg["content"]
        with st.chat_message(role):
            if role == "user":
                st.markdown(content)
            else:
                # Content may be parsed JSON or plain text
                try:
                    parsed = json.loads(content) if isinstance(content, str) else content
                    summary = parsed.get("summary", "")
                    data = parsed.get("data")
                    recs = parsed.get("recommended_actions", [])

                    st.markdown(f"**Executive Summary**\n\n{summary}")

                    if data:
                        st.markdown("**Structured Data**")
                        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                            st.dataframe(pd.DataFrame(data), use_container_width=True)
                        elif isinstance(data, dict):
                            st.json(data)
                        else:
                            st.write(data)

                    if recs:
                        st.markdown("**Recommended Operational Actions**")
                        for r in recs:
                            st.markdown(f'<div class="recommendation-pill">👉 {r}</div>', unsafe_allow_html=True)
                except Exception:
                    st.markdown(content)

    # Chat Input Box
    user_input = st.chat_input("Ask any question regarding sales numbers, inventory levels, or company policies...")
    active_prompt = preset_query or user_input

    if active_prompt:
        st.session_state.messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            t_start = time.time()
            try:
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                last_msg = None

                with st.status("🧠 Processing query...", expanded=True) as status:
                    status.write("🛡️ Evaluating Security Guardrails & Schema Linking...")
                    
                    try:
                        for step_update in agent.stream(
                            {"messages": [{"role": "user", "content": active_prompt}]},
                            config=config,
                            stream_mode="updates"
                        ):
                            step_name = list(step_update.keys())[0] if step_update else ""
                            if step_name == "input_guardrail":
                                status.write("🔗 Schema Linker matched active catalog. Formulating plan...")
                            elif step_name == "planner":
                                plan = step_update.get("planner", {}).get("plan", {})
                                tools = plan.get("tools_to_run", [])
                                if tools:
                                    tool_summary = ", ".join(f"`{t.get('tool_name')}`" for t in tools)
                                    status.write(f"⚡ Executing concurrent tools: {tool_summary}")
                                else:
                                    status.write("💬 Formulating conversational response...")
                            elif step_name == "parallel_tools":
                                status.write("🔎 Performing Hybrid RRF & FlashRank Cross-Encoder reranking...")
                            elif step_name == "format_final_response":
                                resp_msgs = step_update.get("format_final_response", {}).get("messages", [])
                                if resp_msgs:
                                    last_msg = resp_msgs[-1].content
                    except Exception as stream_err:
                        logger.warning(f"[UI] Streaming fallback to invoke: {stream_err}")
                        status.write("⚡ Finalizing response payload...")
                        agent_output = agent.invoke(
                            {"messages": [{"role": "user", "content": active_prompt}]},
                            config=config
                        )
                        last_msg = agent_output["messages"][-1].content

                    elapsed = time.time() - t_start
                    status.update(label=f"✅ Response formulated in {elapsed:.2f}s", state="complete", expanded=False)

                if not last_msg:
                    raise ValueError("No response generated by agent pipeline.")

                parsed_response = json.loads(last_msg)

                summary = parsed_response.get("summary", "")
                data = parsed_response.get("data")
                recs = parsed_response.get("recommended_actions", [])

                st.markdown(f"**Executive Summary**\n\n{summary}")

                if data:
                    st.markdown("**Structured Data**")
                    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                        st.dataframe(pd.DataFrame(data), use_container_width=True)
                    elif isinstance(data, dict):
                        st.json(data)
                    else:
                        st.write(data)

                if recs:
                    st.markdown("**Recommended Operational Actions**")
                    for r in recs:
                        st.markdown(f'<div class="recommendation-pill">👉 {r}</div>', unsafe_allow_html=True)

                st.caption(f"⚡ Completed in {elapsed:.2f}s | Thread: `{st.session_state.thread_id}`")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": last_msg
                })

            except Exception as e:
                logger.error(f"[UI] Error executing query: {e}", exc_info=True)
                st.error(f"Error formulating response: {e}")

# ---------------------------------------------------------------------
# TAB 2: System Architecture Flows (The 3 Pipelines)
# ---------------------------------------------------------------------
with main_tabs[1]:
    st.markdown("### 🗺️ System Architecture & Data Flow")
    st.markdown("Inspect how data flows through our LangGraph multi-agent pipeline across the three distinct architectures:")

    flow_view = st.radio(
        "Select Pipeline Architecture View:",
        [
            "1. Universal Pipeline (End-to-End Hybrid Flow)",
            "2. Arbitrary Excel Pipeline (Calamine + DuckDB + MMR)",
            "3. Arbitrary PDF Pipeline (PyMuPDF + RapidOCR + Structure-Aware Chunking)"
        ],
        horizontal=True
    )

    st.markdown("---")

    # -----------------------------------------------------------------
    # PIPELINE 1: Universal Pipeline
    # -----------------------------------------------------------------
    if "1. Universal Pipeline" in flow_view:
        st.markdown("#### 🌟 1. Universal Pipeline (Hybrid Multi-Modal Orchestration)")
        st.markdown(
            "The **Universal Pipeline** coordinates across arbitrary tabular datasets (Excel) and unstructured "
            "documents (PDF). It leverages dynamic schema linking, single-pass Upfront Planning (`bind_tools`), "
            "and concurrent threadpool execution to answer hybrid business questions with zero blocking."
        )

        mermaid_universal = """
        flowchart TD
            UQ["👤 User Query: Can I return a Power Bank if purchased at discount?"] --> SL["🔗 Dynamic Schema Linker: Injects active _table_catalog and _pdf_catalog"]
            SL --> PLANNER["🧠 Upfront Planner LLM: OpenAI Native Tool Calling (bind_tools)"]
            
            subgraph CONCURRENT ["Parallel ThreadPool Execution"]
                direction TB
                T1["🦆 execute_duckdb_query: SQL Pushdown Aggregations"]
                T2["🔎 search_excel_free_text: MMR Cosine Diversification"]
                T3["📊 aggregate_free_text_semantics: Concurrent Map-Reduce"]
                T4["📄 search_policy_handbook: Structure-Aware Vector Search"]
            end
            
            PLANNER -.->|Calculations and Metrics| T1
            PLANNER -.->|Text Discovery and Feedback| T2
            PLANNER -.->|Subjective Counts and Percentages| T3
            PLANNER -.->|Policies and Handbooks| T4
            
            T1 --> AGG["📦 Context Aggregator: Hydrates and Merges Results"]
            T2 --> AGG
            T3 --> AGG
            T4 --> AGG
            
            AGG --> SYNTH["✍️ Response Synthesizer LLM: Structured Output (json_schema)"]
            SYNTH --> FINAL["🎯 Final Typed Output: Executive Summary + Structured Data + Actions"]

            style UQ fill:#EEF2FF,stroke:#6366F1,stroke-width:2px
            style PLANNER fill:#FEF3C7,stroke:#D97706,stroke-width:2px
            style T1 fill:#F0FDF4,stroke:#16A34A,stroke-width:1px
            style T2 fill:#F0FDF4,stroke:#16A34A,stroke-width:1px
            style T3 fill:#F0FDF4,stroke:#16A34A,stroke-width:1px
            style T4 fill:#F0FDF4,stroke:#16A34A,stroke-width:1px
            style SYNTH fill:#FDF2F8,stroke:#DB2777,stroke-width:2px
            style FINAL fill:#ECFDF5,stroke:#059669,stroke-width:2px
        """
        render_mermaid(mermaid_universal, height=480)

        st.markdown("##### Key Technical Innovations:")
        u_col1, u_col2, u_col3 = st.columns(3)
        with u_col1:
            st.markdown("""
            **1. Single-Pass Planner**
            - No slow multi-turn agent loops.
            - Inspects query against dynamically linked schemas in one prompt.
            - Decides all required tools in a single tool-calling pass.
            """)
        with u_col2:
            st.markdown("""
            **2. Concurrent Execution**
            - SQLite, DuckDB, and ChromaDB execute concurrently on separate threads.
            - Zero thread-blocking between analytical SQL and vector cosine lookups.
            """)
        with u_col3:
            st.markdown("""
            **3. Typed Pydantic Synthesis**
            - Guaranteed JSON schema compliance:
              - `summary`: authoritative prose.
              - `data`: typed numeric values (never formatted strings).
              - `recommended_actions`: pragmatic guidance.
            """)

    # -----------------------------------------------------------------
    # PIPELINE 2: Arbitrary Excel Pipeline
    # -----------------------------------------------------------------
    elif "2. Arbitrary Excel Pipeline" in flow_view:
        st.markdown("#### 📊 2. Arbitrary Excel Pipeline (Rust Calamine + DuckDB + MMR)")
        st.markdown(
            "Engineered to ingest **any arbitrary business Excel file** without schema assumptions. "
            "Parses files at C/Rust speed using `calamine`, cleans currency and percentage anomalies, "
            "registers tables in DuckDB with BM25 FTS, and indexes qualitative text in ChromaDB."
        )

        mermaid_excel = """
        flowchart TD
            EF["📁 Arbitrary Excel File (.xlsx / .xls)"] --> CAL["🦀 Rust Calamine Parser: Fast multi-sheet memory reader"]
            CAL --> CLEAN["🧹 Data Cleaning and Type Coercion: Currency, Percentages, Datetime, snake_case"]
            
            CLEAN --> DUCK["🦆 DuckDB Engine: Auto-creates tables in analytics.duckdb"]
            DUCK --> CAT["📋 _table_catalog: Stores schema, row counts and column samples"]
            DUCK --> FTS["⚡ DuckDB BM25 FTS Index: Instant exact-keyword matching"]

            CLEAN --> VECT["🔍 Free-Text Detection: Scans columns for high-entropy text"]
            VECT --> CHROMA_EXCEL["💎 ChromaDB (excel_free_text): text-embedding-3-small"]
            
            subgraph QUERY_PATH ["Dynamic Execution Paths"]
                direction LR
                Q1["Math / Aggregations"] --> SQL_PUSH["DuckDB SQL Pushdown: SUM, AVG, GROUP BY, JOINs"]
                Q2["Qualitative Feedback"] --> MMR["MMR Vector Search: Suppresses near-duplicates"]
                Q3["Sentiment / Topic Analytics"] --> MAPRED["Map-Reduce Evaluation: Concurrent batch sentiment"]
            end

            CAT -.-> SQL_PUSH
            CHROMA_EXCEL -.-> MMR
            CHROMA_EXCEL -.-> MAPRED

            style EF fill:#ECFDF5,stroke:#059669,stroke-width:2px
            style CAL fill:#FEF3C7,stroke:#D97706,stroke-width:2px
            style DUCK fill:#FFFBEB,stroke:#F59E0B,stroke-width:2px
            style SQL_PUSH fill:#EFF6FF,stroke:#3B82F6,stroke-width:1px
            style MMR fill:#EFF6FF,stroke:#3B82F6,stroke-width:1px
            style MAPRED fill:#EFF6FF,stroke:#3B82F6,stroke-width:1px
        """
        render_mermaid(mermaid_excel, height=520)

        st.markdown("##### Technical Highlights:")
        e_col1, e_col2, e_col3 = st.columns(3)
        with e_col1:
            st.markdown("""
            **Rust Calamine Speed**
            - Directly unpacks `.xlsx` XML payloads at compiled machine speeds.
            - Gracefully falls back to `openpyxl` if malformed XML is detected.
            """)
        with e_col2:
            st.markdown("""
            **Automatic Schema Coercion**
            - Strips `₹`, `$`, `,` and `%` symbols.
            - Converts dirty financial strings into clean `DOUBLE` and `BIGINT` columns.
            - Eliminates DuckDB binder errors during SQL `SUM()` or `AVG()` calls.
            """)
        with e_col3:
            st.markdown("""
            **MMR Diversification**
            - Maximal Marginal Relevance ($\lambda=0.5$) ensures retrieved customer feedback quotes are varied and not repetitive.
            """)

    # -----------------------------------------------------------------
    # PIPELINE 3: Arbitrary PDF Pipeline
    # -----------------------------------------------------------------
    elif "3. Arbitrary PDF Pipeline" in flow_view:
        st.markdown("#### 📄 3. Arbitrary PDF Pipeline (PyMuPDF + RapidOCR + Structure-Aware Chunking)")
        st.markdown(
            "Designed to process **any business PDF**—whether clean digital manuals, table-dense financial reports, "
            "or scanned image documents. Employs a Two-Step Intent Classifier, in-memory 300 DPI OCR, and "
            "Structure-Aware Chunking that preserves tables atomically and binds bullet points."
        )

        mermaid_pdf = """
        flowchart TD
            PF["📄 Arbitrary PDF File (Contracts, Handbooks, SOPs)"] --> FITZ["⚡ PyMuPDF Preprocessor: Extracts vector lines, fonts, tables and images"]
            
            FITZ --> CLASSIFY{"🧠 Two-Step Intent Classifier: Text length and Image presence"}
            CLASSIFY -->|text gte 50 and tables found| DIG_TAB["Digital Table Page"]
            CLASSIFY -->|text gte 50 and no tables| DIG_TXT["Digital Text Page"]
            CLASSIFY -->|text lt 50 and has images| SCAN_OCR["Scanned Image Page"]
            CLASSIFY -->|text lt 50 and 0 images| SPARSE["Digital Sparse Page (Cover)"]

            SCAN_OCR --> ROCR["👁️ RapidOCR (ONNX Runtime): 300 DPI in-memory + 2D line sorting"]
            
            DIG_TAB --> STRUCT["🧩 Structure-Aware Chunking Engine"]
            DIG_TXT --> STRUCT
            ROCR --> STRUCT
            SPARSE --> STRUCT

            subgraph RULES ["Structure Preservation Rules"]
                direction TB
                R1["1. Atomic Tables: Intact Markdown; repeated headers if large"]
                R2["2. Bullet Binding: Binds bullet lists to parent introductory sentence"]
                R3["3. Safe Envelope: 250-char floor to 1200-char ceiling"]
                R4["4. Breadcrumbs: Injects Document, Section, and Page metadata"]
                R5["5. Metadata: Single chunk_type indicator + human-readable chunk_name"]
            end
            
            STRUCT --> R1
            STRUCT --> R2
            STRUCT --> R3
            STRUCT --> R4
            STRUCT --> R5
            
            R1 --> CHROMA["💎 ChromaDB (retail_handbook): text-embedding-3-small"]
            R2 --> CHROMA
            R3 --> CHROMA
            R4 --> CHROMA
            R5 --> CHROMA
            STRUCT --> PDF_CAT["📋 DuckDB _pdf_catalog: Page count, table flags, summaries"]

            style PF fill:#EFF6FF,stroke:#3B82F6,stroke-width:2px
            style CLASSIFY fill:#FEF3C7,stroke:#D97706,stroke-width:2px
            style ROCR fill:#FEE2E2,stroke:#EF4444,stroke-width:2px
            style STRUCT fill:#F0FDF4,stroke:#16A34A,stroke-width:2px
            style CHROMA fill:#ECFDF5,stroke:#059669,stroke-width:2px
            style PDF_CAT fill:#FFFBEB,stroke:#F59E0B,stroke-width:2px
        """
        render_mermaid(mermaid_pdf, height=560)

        st.markdown("##### Technical Highlights:")
        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            st.markdown("""
            **Two-Step Intent Classification**
            - Avoids false-positive OCR on digital cover pages.
            - Only dispatches OCR when text is sparse AND raster images are physically present.
            - Runs 100% locally on CPU via ONNX runtime without external OS dependencies.
            """)
        with p_col2:
            st.markdown("""
            **Atomic Markdown Tables**
            - Converts vector table grids directly into Markdown tables.
            - For multi-page or oversized tables, slices rows and repeats the header row on every slice.
            """)
        with p_col3:
            st.markdown("""
            **Breadcrumb Injection & Identifiers**
            - Prepend `[Document: X | Section: Y | Page: Z]` directly into the embedded text.
            - Generates readable IDs (`retail_handbook_p1_text_c3`) for seamless log tracing.
            """)

# ---------------------------------------------------------------------
# TAB 3: Diagnostics & Retrieval Logs
# ---------------------------------------------------------------------
with main_tabs[2]:
    st.markdown("### 📜 System Diagnostics & Retrieval Audit Logs")
    st.markdown("Inspect live log activity to verify Planner decisions, SQL execution, and vector cosine similarities.")

    log_type = st.radio("Select Log Stream:", ["bot_activity.log (Lifecycle Diagnostics)", "retrieval_data.log (Data Audit Trail)"], horizontal=True)

    if "bot_activity" in log_type:
        log_file = settings.LOGS_DIR / "bot_activity.log"
        if log_file.exists():
            with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            recent_lines = "".join(lines[-100:])
            st.text_area("Recent Activity Logs (Last 100 lines)", recent_lines, height=500)
        else:
            st.info("No bot_activity.log generated yet.")
    else:
        audit_file = settings.LOGS_DIR / "retrieval_data.log"
        if audit_file.exists():
            with open(audit_file, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            blocks = content.split("=" * 80)
            recent_blocks = [b.strip() for b in blocks if b.strip()][-10:]
            for i, b in enumerate(reversed(recent_blocks)):
                with st.expander(f"Audit Record #{len(recent_blocks) - i}"):
                    st.code(b, language="json")
        else:
            st.info("No retrieval_data.log generated yet.")
