"""
DeepEval & Confident AI Observability Engine.
Standardized tracer integration for LangGraph agent workflows, tool calls, and LLM spans.
Streams traces, latency metrics, token expenditures, and live evaluation scores to the Confident AI dashboard.
"""

import os
import functools
from typing import Any, Callable, Dict, List, Optional
from src.config import settings
from src.core.logging import logger

# Ensure Confident AI API key is exposed in environment if defined
active_key = settings.CONFIDENT_AI_API_KEY or settings.CONFIDENT_API_KEY or os.environ.get("CONFIDENT_API_KEY") or os.environ.get("CONFIDENT_AI_API_KEY")
if active_key:
    os.environ["CONFIDENT_AI_API_KEY"] = active_key
    os.environ["CONFIDENT_API_KEY"] = active_key

try:
    from deepeval.tracing import (
        observe,
        update_current_trace,
        update_retriever_span,
        update_tool_span,
        update_llm_span,
        evaluate_trace,
        flush_traces
    )
    TRACING_AVAILABLE = True
except Exception as e:
    TRACING_AVAILABLE = False
    logger.warning(f"DeepEval tracing could not be initialized: {e}")


def is_observability_enabled() -> bool:
    """Returns True if DeepEval tracing is available and Confident AI API key or tracing is configured."""
    return TRACING_AVAILABLE and bool(os.environ.get("CONFIDENT_AI_API_KEY") or settings.CONFIDENT_AI_API_KEY)


def trace_agent_execution(name: str = "hybrid_agent_query", trace_type: str = "agent"):
    """
    Decorator for wrapping root agent calls or LangGraph workflows with DeepEval @observe.
    Gracefully falls back to normal execution if tracing is disabled.
    """
    def decorator(func: Callable):
        if not TRACING_AVAILABLE:
            return func

        @observe(type=trace_type)
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper
    return decorator


def log_trace_metadata(tags: Optional[List[str]] = None, metadata: Optional[Dict[str, Any]] = None):
    """Logs tags and session/thread metadata to the currently active DeepEval trace."""
    if not TRACING_AVAILABLE:
        return
    try:
        update_current_trace(tags=tags or ["retail_poc_1"], metadata=metadata or {})
    except Exception as e:
        logger.debug(f"Failed to update current trace metadata: {e}")


def record_retriever_span(
    query: str,
    retrieved_items: List[Any],
    collection_name: str,
    top_k: int
):
    """Records a vector or keyword retrieval span in Confident AI."""
    if not TRACING_AVAILABLE:
        return
    try:
        texts = []
        for item in retrieved_items:
            if hasattr(item, "page_content"):
                texts.append(item.page_content)
            elif isinstance(item, dict):
                texts.append(item.get("content") or str(item))
            else:
                texts.append(str(item))

        update_retriever_span(
            input=query,
            output=texts,
            metadata={
                "collection": collection_name,
                "top_k": top_k,
                "count_retrieved": len(texts)
            }
        )
    except Exception as e:
        logger.debug(f"Failed to update retriever span: {e}")


def record_tool_span(
    tool_name: str,
    tool_input: Any,
    tool_output: Any,
    metadata: Optional[Dict[str, Any]] = None
):
    """Records a deterministic tool execution span (e.g. DuckDB Text-to-SQL, guardrail checks)."""
    if not TRACING_AVAILABLE:
        return
    try:
        meta = metadata or {}
        update_tool_span(
            name=tool_name,
            input=str(tool_input),
            output=str(tool_output)[:2000],  # Bound output payload
            metadata=meta
        )
    except Exception as e:
        logger.debug(f"Failed to update tool span for {tool_name}: {e}")


def flush_observability_traces():
    """Flushes any pending spans/traces to the Confident AI cloud dashboard."""
    if not TRACING_AVAILABLE:
        return
    try:
        flush_traces()
    except Exception as e:
        logger.debug(f"Failed to flush DeepEval traces: {e}")
