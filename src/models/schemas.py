from typing import Literal, Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field

# =====================================================================
# Upfront Planner Schemas (Option 2)
# =====================================================================

ToolNameType = Literal[
    "execute_duckdb_query",
    "search_excel_free_text",
    "aggregate_free_text_semantics",
    "query_inventory",
    "query_product_analytics",
    "query_sales_analytics",
    "query_store_analytics",
    "query_transactions",
    "search_policy_handbook",
    "execute_sql_query"
]

class ToolCallRequest(BaseModel):
    tool_name: ToolNameType = Field(description="Name of the tool to execute")
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Parameters to pass to the tool (e.g. {'needs_reorder_only': True} or {'query': 'reordering policy'})"
    )

class Plan(BaseModel):
    tools_to_run: List[ToolCallRequest] = Field(
        default_factory=list,
        description="List of tools to execute concurrently. If query needs both SQLite numbers and ChromaDB policies, include both tools here."
    )

# =====================================================================
# Final Response Schemas (Envelope Pattern)
# =====================================================================

class SourceCitation(BaseModel):
    type: Literal["sqlite", "chromadb"] = Field(
        description="The retrieval engine used: strictly 'sqlite' or 'chromadb'"
    )
    reference: str = Field(
        description="The specific database table (for sqlite) or document/collection name (for chromadb)"
    )
    page_or_id: Optional[str] = Field(
        default=None,
        description="Record ID, product code, or page number if applicable"
    )
    supports: List[str] = Field(
        default_factory=list,
        description="List of specific data points, business rules, formulas, thresholds, or logic from this tool result that were actually utilized in forming the answer"
    )

class FinalAgentResponse(BaseModel):
    summary: str = Field(
        description="Direct 1-2 sentence human-readable answer answering the user's question"
    )
    data: Optional[Union[Dict[str, Any], List[Any], str, int, float, bool]] = Field(
        default=None,
        description="Arbitrary structured data payload: product lists, inventory tables, policy clauses, or aggregations"
    )
    recommended_actions: List[str] = Field(
        default_factory=list,
        description="Actionable next steps or recommendations"
    )

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User's query")
    session_id: Optional[str] = Field(default=None, description="Optional session or conversation ID")

class ChatResponse(BaseModel):
    success: bool = True
    session_id: Optional[str] = None
    response: FinalAgentResponse

class HealthCheck(BaseModel):
    status: str = "ok"
    version: str
    duckdb_connected: bool = True
    chroma_connected: bool

class ExcelUploadResponse(BaseModel):
    success: bool
    filename: str
    sheet_count: int
    tables_created: List[str]
    s3_uri: Optional[str] = None
    details: List[Dict[str, Any]] = Field(default_factory=list)

class PdfUploadResponse(BaseModel):
    success: bool
    source_file: str
    doc_title: str
    total_pages: int
    total_chunks: int
    has_tables: bool
    has_scanned_pages: bool
    s3_uri: Optional[str] = None
    classification_counts: Dict[str, int] = Field(default_factory=dict)

# =====================================================================
# Guardrail Schemas
# =====================================================================

GuardrailCategory = Literal[
    "VALID_BUSINESS_QUERY",
    "PROMPT_INJECTION",
    "OUT_OF_SCOPE",
    "INAPPROPRIATE_LANGUAGE"
]

class GuardrailResult(BaseModel):
    is_safe: bool = Field(
        description="True if query is a legitimate business/data question or greeting, False otherwise"
    )
    category: GuardrailCategory = Field(
        description="Classification: VALID_BUSINESS_QUERY, PROMPT_INJECTION, or OUT_OF_SCOPE"
    )
    reason: str = Field(
        description="Concise rationale for the classification decision"
    )
    suggested_refusal: Optional[str] = Field(
        default=None,
        description="Pre-canned authoritative polite refusal message if is_safe is False"
    )




