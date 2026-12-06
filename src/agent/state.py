from typing import TypedDict, List, Optional, Dict, Any, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    plan: Optional[Dict[str, Any]]
    retrieved_context: Optional[str]
    active_tables: Optional[List[str]]
    guardrail_result: Optional[Dict[str, Any]]
    pii_vault: Optional[Dict[str, str]]
