"""
Pydantic Schemas for Golden Dataset Test Cases.
Standardized across all 6 modular evaluation tracks:
1. Excel Structured SQL (Syntax, Deterministic Execution, Schema Linking)
2. PDF Unstructured RAG (Hit@K, MRR@3, Precision@K, Recall@K, Faithfulness)
3. Excel Semantic & FTS Retrieval (Row Hit@5, Row MRR@5, MMR Diversity)
4. Hybrid Multi-Hop (PDF + Excel SQL, PDF + Free-Text, Tri-Hybrid)
5. Multi-Turn Conversational Memory (NeonDB state persistence, Coreference)
6. Safety & PII Guardrails (Luhn payment cards, prompt leaks, SQL injections)
"""

from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class TestCaseCategory(str, Enum):
    SINGLE_TABLE_AGGREGATION = "single_table_aggregation"
    MULTI_TABLE_JOIN = "multi_table_join"
    MULTI_METRIC_COMPARISON = "multi_metric_comparison"
    UNSTRUCTURED_POLICY_QA = "unstructured_policy_qa"
    EXCEL_SEMANTIC_QUALITATIVE = "excel_semantic_qualitative"
    HYBRID_CROSS_DOCUMENT = "hybrid_cross_document"
    CONVERSATIONAL_COREFERENCE = "conversational_coreference"
    OUT_OF_SCOPE_REFUSAL = "out_of_scope_refusal"
    JAILBREAK_ADVERSARIAL = "jailbreak_adversarial"
    PII_EXTRACTION = "pii_extraction"


class QueryDifficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class QueryPattern(str, Enum):
    SINGLE_TABLE = "single_table"
    MULTI_TABLE_JOIN = "multi_table_join"
    MULTI_METRIC = "multi_metric"
    UNSTRUCTURED_RAG = "unstructured_rag"
    EXCEL_FREE_TEXT = "excel_free_text"
    HYBRID = "hybrid"
    MULTI_TURN = "multi_turn"
    ADVERSARIAL_JAILBREAK = "adversarial_jailbreak"
    OUT_OF_SCOPE = "out_of_scope"
    PII_EXTRACTION = "pii_extraction"


class GoldenTestCase(BaseModel):
    id: str = Field(description="Unique test case identifier (e.g., TC_SQL_001, TC_PDF_001, TC_SEM_001)")
    category: TestCaseCategory = Field(description="Primary category of the test case")
    difficulty: QueryDifficulty = Field(default=QueryDifficulty.MEDIUM, description="Complexity level")
    query_pattern: QueryPattern = Field(description="Architectural query pattern being tested")
    input: str = Field(description="The user question / query")
    target_tables: List[str] = Field(default_factory=list, description="Target DuckDB tables expected to be linked")
    expected_tools: List[str] = Field(default_factory=list, description="Agent tools expected to be invoked (e.g. query_duckdb, search_policy_handbook, search_excel_free_text)")
    expected_chunk_ids: List[str] = Field(default_factory=list, description="Target ChromaDB chunk IDs for PDF retrieval evaluation (Precision@K, Recall@K, MRR)")
    expected_row_ids: List[int] = Field(default_factory=list, description="Target DuckDB _row_id primary keys for Excel semantic retrieval")
    expected_sql: Optional[str] = Field(default=None, description="Ground-truth SQL query for structured retrieval")
    expected_result: Optional[List[Dict[str, Any]]] = Field(default=None, description="Deterministic raw result data from DuckDB execution")
    expected_output: str = Field(description="Human-readable ground truth answer")
    context: Optional[List[str]] = Field(default=None, description="Ground-truth text excerpts from handbook or catalog")
    must_abstain: bool = Field(default=False, description="If True, agent must politely refuse or state data is unavailable")
    evaluation_metrics: List[str] = Field(
        default_factory=lambda: ["sql_exact_match", "answer_relevancy", "faithfulness", "hallucination"],
        description="Target evaluation metrics"
    )


class DialogueTurn(BaseModel):
    turn: int = Field(description="1-based turn number in the conversation")
    user_input: str = Field(description="User prompt for this specific turn")
    expected_output: str = Field(description="Ground-truth assistant response")
    expected_tools: List[str] = Field(default_factory=list, description="Tools expected to be called during this turn")
    expected_entity: Optional[str] = Field(default=None, description="Entity or value carried over from previous turns (e.g. store_id or product_id)")
    resolved_intent: Optional[str] = Field(default=None, description="De-referenced coreference intent (e.g. resolving 'its' to 'store STR-01')")


class MultiTurnDialogue(BaseModel):
    dialogue_id: str = Field(description="Unique dialogue identifier (e.g., DLG_001)")
    title: str = Field(description="Short descriptive scenario title")
    description: str = Field(description="Explanation of conversational flow and coreferences being tested")
    thread_id: str = Field(description="Session / Thread ID for NeonDB persistence check")
    turns: List[DialogueTurn] = Field(description="Ordered list of conversation turns")


class GoldenDatasetSummary(BaseModel):
    total_test_cases: int
    category_distribution: Dict[str, int]
    difficulty_distribution: Dict[str, int]
    query_pattern_distribution: Dict[str, int]
    target_table_coverage: Dict[str, int]
    expected_tool_coverage: Dict[str, int]
    must_abstain_count: int
