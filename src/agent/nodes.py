import concurrent.futures
import json
from typing import Literal, Dict, Any, List
import httpx
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import settings
from src.core.logging import logger
from src.models.schemas import Plan, ToolCallRequest, FinalAgentResponse
from src.tools import all_tools
from src.tools.duckdb_tools import execute_duckdb_query
from src.tools.excel_vector_tools import search_excel_free_text
from src.tools.batch_semantic_tools import aggregate_free_text_semantics
from src.tools.chroma_tools import search_policy_handbook
from src.agent.state import AgentState
from src.agent.prompts import PLANNER_SYSTEM_PROMPT, FORMATTER_SYSTEM_PROMPT, create_dynamic_planner_prompt
from src.db.schema_linker import link_relevant_tables, get_linked_schema_context_for_query
from src.agent.guardrails import run_input_guardrail
from src.agent.pii_engine import tokenize_query_pii, detokenize_response_pii
from src.core.observability import (
    record_retriever_span,
    record_tool_span,
    log_trace_metadata
)

# Fast lookup for tool execution
TOOL_MAP = {tool.name: tool for tool in all_tools}

# Active tools bound natively to planner LLM
ACTIVE_PLANNER_TOOLS = [
    execute_duckdb_query,
    search_excel_free_text,
    aggregate_free_text_semantics,
    search_policy_handbook
]

# Persistent HTTP client with connection pooling and TCP keep-alive
_shared_http_client = httpx.Client(
    timeout=httpx.Timeout(20.0, connect=5.0),
    limits=httpx.Limits(max_keepalive_connections=20, max_connections=40, keepalive_expiry=60.0)
)

_planner_llm = None
_structured_llm = None

def get_planner_llm():
    """Returns cached LLM natively bound to the active tools via bind_tools."""
    global _planner_llm
    if _planner_llm is None:
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not configured in settings or environment.")
        base_llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=settings.TEMPERATURE,
            max_tokens=800,
            http_client=_shared_http_client
        )
        _planner_llm = base_llm.bind_tools(ACTIVE_PLANNER_TOOLS)
    return _planner_llm

def get_structured_llm():
    """Returns cached LLM bound to FinalAgentResponse with persistent HTTP pooling."""
    global _structured_llm
    if _structured_llm is None:
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not configured in settings or environment.")
        base_llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=settings.TEMPERATURE,
            max_tokens=2500,
            http_client=_shared_http_client
        )
        _structured_llm = base_llm.with_structured_output(FinalAgentResponse, method="function_calling")
    return _structured_llm

def input_guardrail_node(state: AgentState) -> Dict[str, Any]:
    """
    Step 0: Sanitizes inbound PII via Ephemeral Tokenization, then evaluates
    the query against Tier 1 Heuristics and Tier 2 Semantic Intent.
    If unsafe or out-of-scope, records guardrail_result so downstream tools are completely bypassed.
    """
    all_msgs = list(state.get("messages", []))
    last_human_msgs = [m.content for m in all_msgs if isinstance(m, HumanMessage)]
    last_human = str(last_human_msgs[-1]) if last_human_msgs else ""
    history = all_msgs[:-1] if all_msgs else []

    # 1. Inbound PII Tokenization & Redaction
    sanitized_query, pii_vault = tokenize_query_pii(last_human)
    updated_messages = None
    if pii_vault or sanitized_query != last_human:
        logger.info(f"[Agent: PII] Tokenized inbound query. Tokens mapped: {list(pii_vault.keys())}")
        if all_msgs and isinstance(all_msgs[-1], HumanMessage):
            msg_id = getattr(all_msgs[-1], "id", None)
            updated_msg = HumanMessage(content=sanitized_query, id=msg_id) if msg_id else HumanMessage(content=sanitized_query)
            updated_messages = [updated_msg]

    logger.info(f"[Agent: Guardrail] Inspecting user query: '{sanitized_query[:80]}...'")
    guardrail_res = run_input_guardrail(sanitized_query, recent_history=history)

    result_dict: Dict[str, Any] = {
        "guardrail_result": guardrail_res.model_dump(),
        "pii_vault": pii_vault
    }
    if updated_messages:
        result_dict["messages"] = updated_messages

    return result_dict

def route_after_input_guardrail(state: AgentState) -> Literal["planner", "format_final_response"]:
    """
    Conditional edge:
    - If query violates guardrail -> Route directly to format_final_response with pre-canned refusal.
    - If query is a conversational greeting -> Fast-track directly to format_final_response (skips planner LLM).
    - If query is safe business question -> Proceed to planner.
    """
    gr_dict = state.get("guardrail_result") or {}
    is_safe = gr_dict.get("is_safe", True)
    if not is_safe:
        logger.warning(f"[Agent: Guardrail Router] Query rejected ({gr_dict.get('category')}: {gr_dict.get('reason')}). Bypassing planner.")
        return "format_final_response"

    # Fast-track conversational greetings straight to format_final_response (skips Planner LLM completely)
    if gr_dict.get("reason") == "Standard polite conversational greeting":
        logger.info("[Agent: Guardrail Router] Conversational greeting detected. Bypassing planner LLM.")
        return "format_final_response"

    return "planner"

def _trim_planner_messages(all_messages: List[Any], max_history: int = 4) -> List[Any]:
    """
    Applies a sliding window to conversation history and strips heavy JSON `data`
    payloads from past AIMessages, retaining only their `summary` for coreference context.
    """
    if not all_messages:
        return []

    history = all_messages[:-1][-max_history:] if max_history > 0 else []
    trimmed: List[Any] = []

    for msg in history:
        if isinstance(msg, AIMessage) and isinstance(msg.content, str):
            raw = msg.content.strip()
            if raw.startswith("{"):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and parsed.get("summary"):
                        trimmed.append(AIMessage(content=str(parsed["summary"])))
                        continue
                except (json.JSONDecodeError, TypeError):
                    pass
        trimmed.append(msg)

    trimmed.append(all_messages[-1])
    return trimmed

def planner_node(state: AgentState):
    """
    Step 1: The Upfront Planner analyzes the query and selects all needed
    tools in a single pass via Native Tool Calling (bind_tools).
    Dynamically links relevant table schemas into the cached prompt prefix,
    and maintains active_tables across multi-turn follow-ups.
    """
    planner_llm = get_planner_llm()
    last_human_msgs = [m.content for m in state["messages"] if isinstance(m, HumanMessage)]
    last_human = str(last_human_msgs[-1]) if last_human_msgs else ""
    logger.info(f"[Agent: Planner] Planning tools for query: '{last_human[:80]}...'")

    # Schema linking with multi-turn table retention
    active_tables = state.get("active_tables") or []
    linked_tables = link_relevant_tables(last_human, active_tables=active_tables, max_tables=4)
    schema_context = get_linked_schema_context_for_query(last_human, active_tables=active_tables, max_tables=4)

    # Prompt caching optimization: static instructions first, dynamic schema cards last
    dynamic_planner_prompt = create_dynamic_planner_prompt(schema_context)
    trimmed_history = _trim_planner_messages(state["messages"], max_history=4)
    messages = [dynamic_planner_prompt] + trimmed_history

    try:
        response: AIMessage = planner_llm.invoke(messages)
        tool_call_requests = []
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                tool_call_requests.append({
                    "tool_name": tc["name"],
                    "parameters": tc.get("args") or {}
                })
        plan_dict = {"tools_to_run": tool_call_requests}
        tools_summary = [f"{t['tool_name']}({t.get('parameters', {})})" for t in tool_call_requests]
        logger.info(f"[Agent: Planner] Selected {len(tool_call_requests)} tool(s) via native bind_tools: {', '.join(tools_summary)}")
    except Exception as e:
        logger.error(f"[Agent: Planner] Planning error: {e}. Defaulting to empty plan.")
        plan_dict = {"tools_to_run": []}

    return {
        "plan": plan_dict,
        "active_tables": linked_tables,
        "retrieved_context": ""
    }

def _execute_single_tool(call_item: Any, user_query: str) -> str:
    """Worker function to execute a single tool safely inside a parallel thread."""
    if isinstance(call_item, dict):
        tool_name = call_item.get("tool_name", "")
        params = dict(call_item.get("parameters") or {})
    else:
        tool_name = getattr(call_item, "tool_name", "")
        params = dict(getattr(call_item, "parameters", {}) or {})

    # Safety default: if search_policy_handbook query is missing, use user query
    if tool_name == "search_policy_handbook" and not params.get("query"):
        params["query"] = user_query

    if tool_name not in TOOL_MAP:
        logger.warning(f"[Agent: ParallelTools] Unknown tool: '{tool_name}'")
        return f"--- TOOL RESULT: {tool_name} ---\nError: Unknown tool '{tool_name}'"

    try:
        logger.info(f"[Agent: ParallelTools] Executing '{tool_name}' concurrently with params: {params}")
        tool_fn = TOOL_MAP[tool_name]
        result = tool_fn.invoke(params)
        content_preview = str(result)[:100].replace("\n", " ")
        logger.info(f"[Agent: ParallelTools] '{tool_name}' finished: {content_preview}...")

        # Record DeepEval Tool Span
        record_tool_span(
            tool_name=tool_name,
            tool_input=params,
            tool_output=result,
            metadata={"source": "agent_execution"}
        )

        return f"--- TOOL RESULT ({tool_name}) ---\n{result}"
    except Exception as e:
        logger.error(f"[Agent: ParallelTools] Error executing '{tool_name}': {e}")
        return f"--- TOOL RESULT ({tool_name}) ---\nError executing tool: {e}"

def parallel_tool_execution_node(state: AgentState):
    """
    Step 2: Concurrently executes all planned tools using Python's ThreadPoolExecutor.
    SQLite and ChromaDB run simultaneously on parallel threads.
    """
    plan = state.get("plan")
    raw_tools = []
    if isinstance(plan, dict):
        raw_tools = plan.get("tools_to_run", [])
    elif hasattr(plan, "tools_to_run"):
        raw_tools = plan.tools_to_run

    if not raw_tools:
        logger.info("[Agent: ParallelTools] No tools to execute in plan.")
        return {"retrieved_context": ""}

    # Parse each tool into ToolCallRequest
    tool_calls: List[ToolCallRequest] = []
    for item in raw_tools:
        if isinstance(item, ToolCallRequest):
            tool_calls.append(item)
        elif isinstance(item, dict):
            tool_calls.append(ToolCallRequest(**item))

    # Deduplicate identical tool calls (same tool_name and same parameters)
    unique_calls: List[ToolCallRequest] = []
    seen = set()
    for tc in tool_calls:
        params_key = tuple(sorted((k, str(v)) for k, v in (tc.parameters or {}).items()))
        key = (tc.tool_name, params_key)
        if key not in seen:
            seen.add(key)
            unique_calls.append(tc)
        else:
            logger.info(f"[Agent: ParallelTools] Deduplicating identical tool call: {tc.tool_name}({tc.parameters})")

    tool_calls = unique_calls
    user_query = [m.content for m in state["messages"] if isinstance(m, HumanMessage)][-1]
    logger.info(f"[Agent: ParallelTools] Dispatching {len(tool_calls)} unique tool(s) simultaneously on parallel threads...")

    tool_results: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tool_calls)) as executor:
        futures = [
            executor.submit(_execute_single_tool, call_item, user_query)
            for call_item in tool_calls
        ]
        for future in concurrent.futures.as_completed(futures):
            tool_results.append(future.result())

    aggregated_context = "\n\n".join(tool_results)
    return {"retrieved_context": aggregated_context}

def format_final_response_node(state: AgentState):
    """
    Step 3: Synthesizes the user query and all retrieved tool outputs into
    the strictly validated Pydantic FinalAgentResponse object via native json_schema.
    """
    logger.info("[Agent: Formatter] Synthesizing final response via Pydantic json_schema...")
    structured_llm = get_structured_llm()
    
    retrieved_context = state.get("retrieved_context", "")
    all_msgs = state.get("messages", [])

    # Separate previous conversation history from the latest user message
    if all_msgs:
        history = all_msgs[:-1]
        latest_user_msg = all_msgs[-1]
        user_text = latest_user_msg.content if hasattr(latest_user_msg, "content") else str(latest_user_msg)
    else:
        history = []
        user_text = "Hello"

    # Check for Guardrail Rejections
    pii_vault = state.get("pii_vault") or {}
    guardrail_data = state.get("guardrail_result")
    if guardrail_data and not guardrail_data.get("is_safe", True):
        refusal_text = guardrail_data.get("suggested_refusal") or (
            "I cannot fulfill this request as it falls outside authorized operational boundaries."
        )
        if guardrail_data.get("category") == "INAPPROPRIATE_LANGUAGE":
            recommended_actions = [
                "Rephrase your question using professional business terminology.",
                "Inquire about sales performance, stock levels, or store return policies."
            ]
        else:
            recommended_actions = [
                "Ask an enterprise business question regarding sales transactions, revenue, or inventory.",
                "Inquire about store policies, return/refund procedures, or customer FAQs."
            ]

        guardrail_resp = FinalAgentResponse(
            summary=refusal_text,
            data=None,
            recommended_actions=recommended_actions
        )
        safe_refusal_json = detokenize_response_pii(guardrail_resp.model_dump_json(indent=2), vault=pii_vault)
        return {
            "messages": [AIMessage(content=safe_refusal_json)],
            "retrieved_context": "",
            "plan": None,
            "guardrail_result": guardrail_data,
            "pii_vault": None
        }

    # Fast-path for zero-context conversational greetings (drops greeting latency to ~0.001s)
    clean_user = user_text.strip().lower().rstrip("!?.")
    if not retrieved_context and clean_user in {"hi", "hello", "hey", "hii", "good morning", "good afternoon", "good evening", "greetings", "thanks", "thank you"}:
        greeting_resp = FinalAgentResponse(
            summary="Hello! I am your Enterprise Data Assistant. I can help you analyze sales transactions, inventory levels, store performance, and business policies across your files.",
            data=None,
            recommended_actions=[
                "Ask for sales performance or revenue aggregations.",
                "Check products low in stock or needing reorder.",
                "Explore company operational policies and guidelines."
            ]
        )
        safe_greeting_json = detokenize_response_pii(greeting_resp.model_dump_json(indent=2), vault=pii_vault)
        return {
            "messages": [AIMessage(content=safe_greeting_json)],
            "retrieved_context": "",
            "plan": None,
            "pii_vault": None
        }

    synthesis_messages = [FORMATTER_SYSTEM_PROMPT]
    # Include recent conversation turns for context (e.g. past 4 messages)
    if history:
        synthesis_messages.extend(history[-4:])

    # Attach retrieved tool context directly to the active query
    if retrieved_context:
        prompt_content = f"RETRIEVED TOOL DATA FOR THIS QUERY:\n{retrieved_context}\n\nUSER QUESTION: {user_text}"
    else:
        prompt_content = user_text

    synthesis_messages.append(HumanMessage(content=prompt_content))

    try:
        structured_output: FinalAgentResponse = structured_llm.invoke(synthesis_messages)
        if structured_output is None:
            raise ValueError("Structured output LLM returned None or empty response.")
        json_str = structured_output.model_dump_json(indent=2)
    except Exception as e:
        logger.warning(f"[Agent: Formatter] Structured output error: {e}. Fallback triggered.")
        fallback_summary = (
            "Retrieved the requested data from your database. Displaying the records below."
            if retrieved_context else
            "I could not retrieve a structured response for your request. Please try again or rephrase."
        )
        fallback = FinalAgentResponse(
            summary=fallback_summary,
            data={"raw_preview": retrieved_context[:1500]} if retrieved_context else None,
            recommended_actions=[
                "Filter your query by specific criteria (e.g. store, product, date range) for more targeted insights.",
                "Request specific business aggregates like total revenue, profit margin, or inventory status."
            ]
        )
        json_str = fallback.model_dump_json(indent=2)

    # Outbound PII De-tokenization & Safety Sweep
    final_sanitized_json = detokenize_response_pii(json_str, vault=pii_vault)

    return {
        "messages": [AIMessage(content=final_sanitized_json)],
        "retrieved_context": "",
        "plan": None,
        "pii_vault": None
    }

def route_from_planner(state: AgentState) -> Literal["parallel_tools", "format_final_response"]:
    """
    Conditional edge: If the plan specifies tools, route to parallel execution.
    If no tools are needed (e.g. conversational greetings), skip straight to response.
    """
    plan = state.get("plan")
    raw_tools = []
    if isinstance(plan, dict):
        raw_tools = plan.get("tools_to_run", [])
    elif hasattr(plan, "tools_to_run"):
        raw_tools = plan.tools_to_run

    if raw_tools:
        logger.info(f"[Agent: Router] Plan contains {len(raw_tools)} tool(s). Routing to 'parallel_tools'.")
        return "parallel_tools"
    logger.info("[Agent: Router] Plan has 0 tools. Routing straight to 'format_final_response'.")
    return "format_final_response"
