import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk

from src.config import settings
from src.core.logging import logger
from src.core.s3_client import upload_file_to_s3
from src.models.schemas import ChatRequest, ChatResponse, HealthCheck, FinalAgentResponse, ExcelUploadResponse, PdfUploadResponse
from src.db.ingest import ensure_data_ready
from src.db.duckdb_client import is_duckdb_catalog_ready
from src.db.chroma_client import is_chroma_ready
from src.db.excel_engine import ingest_arbitrary_excel_to_duckdb
from src.db.pdf_engine import ingest_arbitrary_pdf
from src.agent.graph import get_agent

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure databases are indexed
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    ensure_data_ready()
    # Warm up agent
    get_agent()
    yield
    # Shutdown
    logger.info(f"Shutting down {settings.APP_NAME}")

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Enterprise Multi-Modal Agentic Retail Assistant (LangGraph + OpenAI + SQLite + ChromaDB)",
    lifespan=lifespan
)

# Production CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", response_model=HealthCheck, tags=["System"])
async def health_check():
    return HealthCheck(
        status="ok",
        version=settings.APP_VERSION,
        duckdb_connected=is_duckdb_catalog_ready(),
        chroma_connected=is_chroma_ready()
    )

@app.post("/upload/excel", response_model=ExcelUploadResponse, tags=["Data Ingestion"])
def upload_excel(file: UploadFile = File(...)):
    """
    Upload and dynamically ingest an arbitrary Excel (.xlsx, .xls) spreadsheet.
    Extracts all sheets, sanitizes table & column names, cleans dirty formatting (currency/percentages),
    profiles schema summaries with DuckDB SUMMARIZE, indexes free-text columns in ChromaDB,
    and updates the dynamic table catalog for the LangGraph Q&A agent.
    """
    if not (file.filename.endswith(".xlsx") or file.filename.endswith(".xls")):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.filename}'. Only .xlsx and .xls Excel files are supported."
        )

    save_path = settings.DATA_DIR / file.filename
    try:
        content = file.file.read()
        with open(save_path, "wb") as f:
            f.write(content)
        logger.info(f"[API: /upload/excel] Saved uploaded file to {save_path} ({len(content)} bytes)")
    except Exception as e:
        logger.error(f"[API: /upload/excel] Failed to save file {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    try:
        summaries = ingest_arbitrary_excel_to_duckdb(save_path)
        tables = [s["table_name"] for s in summaries]
        s3_uri = upload_file_to_s3(save_path, key_prefix="uploads/excel")
        return ExcelUploadResponse(
            success=True,
            filename=file.filename,
            sheet_count=len(summaries),
            tables_created=tables,
            s3_uri=s3_uri,
            details=summaries
        )
    except Exception as e:
        logger.error(f"[API: /upload/excel] Ingestion failed for {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to ingest Excel file: {str(e)}")

@app.post("/upload/pdf", response_model=PdfUploadResponse, tags=["Data Ingestion"])
def upload_pdf(file: UploadFile = File(...)):
    """
    Upload and dynamically ingest an arbitrary PDF document (digital text, tables, or scanned).
    Applies adaptive two-step classification, extracts tables to Markdown, executes RapidOCR on scans,
    performs structure-aware chunking with breadcrumb context, indexes chunks into ChromaDB,
    and updates the dynamic DuckDB _pdf_catalog.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.filename}'. Only .pdf files are supported."
        )

    save_path = settings.DATA_DIR / file.filename
    try:
        content = file.file.read()
        with open(save_path, "wb") as f:
            f.write(content)
        logger.info(f"[API: /upload/pdf] Saved uploaded file to {save_path} ({len(content)} bytes)")
    except Exception as e:
        logger.error(f"[API: /upload/pdf] Failed to save file {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    try:
        result = ingest_arbitrary_pdf(save_path)
        s3_uri = upload_file_to_s3(save_path, key_prefix="uploads/pdf")
        return PdfUploadResponse(**result, s3_uri=s3_uri)
    except Exception as e:
        logger.error(f"[API: /upload/pdf] Ingestion failed for {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to ingest PDF file: {str(e)}")



@app.post("/chat", response_model=ChatResponse, tags=["Agent"])
async def chat_endpoint(request: ChatRequest):
    """
    Primary chat endpoint: takes user query, routes through LangGraph agent,
    and returns strictly validated envelope JSON with dynamic source attribution.
    """
    session_id = request.session_id or "default_session"
    logger.info(f"[API: /chat] Received query: '{request.query[:80]}...' (session={session_id})")
    agent = get_agent()

    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=request.query)]},
            config={"configurable": {"thread_id": session_id}}
        )
        last_message = result["messages"][-1].content

        # Parse JSON into validated Pydantic model
        if isinstance(last_message, str):
            parsed_dict = json.loads(last_message)
            final_response = FinalAgentResponse(**parsed_dict)
        elif isinstance(last_message, dict):
            final_response = FinalAgentResponse(**last_message)
        else:
            raise ValueError("Unexpected agent output format")

        return ChatResponse(
            success=True,
            session_id=request.session_id,
            response=final_response
        )
    except Exception as e:
        logger.error(f"[API: /chat] Error processing query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/stream", tags=["Agent"])
async def chat_stream_endpoint(request: ChatRequest):
    """
    Streaming chat endpoint: Streams token chunks in real-time as Server-Sent Events (SSE).
    Reduces perceived latency to < 1.0s.
    """
    session_id = request.session_id or "default_session"
    logger.info(f"[API: /chat/stream] Streaming query: '{request.query[:80]}...' (session={session_id})")
    agent = get_agent()

    def event_generator():
        try:
            for msg, metadata in agent.stream(
                {"messages": [HumanMessage(content=request.query)]},
                stream_mode="messages",
                config={"configurable": {"thread_id": session_id}}
            ):
                node = metadata.get("langgraph_node", "")
                if node == "format_final_response" and isinstance(msg, (AIMessage, AIMessageChunk)) and not isinstance(msg, HumanMessage):
                    if msg.content:
                        yield f"data: {json.dumps({'chunk': msg.content})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"[API: /chat/stream] Stream error: {e}", exc_info=True)
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/reindex", tags=["System"])
async def trigger_reindex(background_tasks: BackgroundTasks):
    """Asynchronously triggers re-indexing of Excel and PDF handbook."""
    background_tasks.add_task(ensure_data_ready, force_reindex=True)
    return {"message": "Reindexing triggered in background."}

