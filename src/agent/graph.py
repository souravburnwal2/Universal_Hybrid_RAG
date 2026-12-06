from typing import Optional, Any
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src.agent.state import AgentState
from src.agent.nodes import (
    input_guardrail_node,
    route_after_input_guardrail,
    planner_node,
    parallel_tool_execution_node,
    format_final_response_node,
    route_from_planner
)
from src.core.observability import trace_agent_execution, log_trace_metadata

def build_agent_graph(checkpointer: Optional[Any] = None):
    """
    Builds and compiles the high-performance Guardrail + Planner + Concurrent Tool Execution graph.
    Flow:
      START -> input_guardrail -> [conditional: planner OR format_final_response]
      planner -> [conditional: parallel_tools OR format_final_response]
      parallel_tools -> format_final_response -> END
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("input_guardrail", input_guardrail_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("parallel_tools", parallel_tool_execution_node)
    workflow.add_node("format_final_response", format_final_response_node)

    workflow.add_edge(START, "input_guardrail")
    workflow.add_conditional_edges("input_guardrail", route_after_input_guardrail, {
        "planner": "planner",
        "format_final_response": "format_final_response"
    })
    workflow.add_conditional_edges("planner", route_from_planner, {
        "parallel_tools": "parallel_tools",
        "format_final_response": "format_final_response"
    })
    workflow.add_edge("parallel_tools", "format_final_response")
    workflow.add_edge("format_final_response", END)

    return workflow.compile(checkpointer=checkpointer)

class SafeCompiledAgent:
    """
    Transparent proxy around CompiledStateGraph ensuring that invocations
    never fail with 'Checkpointer requires one or more of the following configurable keys'
    if the caller omits thread_id in config.
    """
    def __init__(self, agent):
        self._agent = agent

    def _ensure_config(self, config: Optional[dict] = None) -> dict:
        cfg = dict(config) if config else {}
        configurable = dict(cfg.get("configurable", {}))
        if "thread_id" not in configurable and "checkpoint_id" not in configurable:
            configurable["thread_id"] = "default_session"
        cfg["configurable"] = configurable
        return cfg

    @trace_agent_execution(name="agent_graph_invoke", trace_type="agent")
    def invoke(self, input, config=None, **kwargs):
        cfg = self._ensure_config(config)
        thread_id = cfg.get("configurable", {}).get("thread_id", "default_session")
        log_trace_metadata(tags=["agent_graph", "langgraph"], metadata={"thread_id": thread_id})
        try:
            return self._agent.invoke(input, config=cfg, **kwargs)
        except Exception as e:
            err_str = str(e).lower()
            if any(term in err_str for term in ["ssl connection has been closed", "consuming input failed", "connection closed", "broken pipe", "terminating connection"]):
                from src.core.logging import logger
                from src.db.postgres_checkpointer import get_pool
                logger.warning(f"[SafeCompiledAgent] Detected dropped NeonDB connection ({e}). Recycling pool and retrying invoke...")
                pool = get_pool()
                if pool is not None:
                    try:
                        pool.check()
                    except Exception:
                        pass
                return self._agent.invoke(input, config=cfg, **kwargs)
            raise

    def stream(self, input, config=None, **kwargs):
        return self._agent.stream(input, config=self._ensure_config(config), **kwargs)

    async def ainvoke(self, input, config=None, **kwargs):
        return await self._agent.ainvoke(input, config=self._ensure_config(config), **kwargs)

    async def astream(self, input, config=None, **kwargs):
        async for chunk in self._agent.astream(input, config=self._ensure_config(config), **kwargs):
            yield chunk

    def get_state(self, config=None, **kwargs):
        return self._agent.get_state(self._ensure_config(config), **kwargs)

    def update_state(self, config=None, values=None, **kwargs):
        return self._agent.update_state(self._ensure_config(config), values, **kwargs)

    def __getattr__(self, name):
        return getattr(self._agent, name)

# PostgreSQL checkpointer for stateful multi-turn threads backed by NeonDB
from src.db.postgres_checkpointer import init_postgres_checkpointer

_compiled_agent = None

def get_agent(checkpointer: Optional[Any] = None):
    """Returns the compiled agent instance with multi-turn checkpointer and fallback thread safety."""
    global _compiled_agent
    if _compiled_agent is None:
        active_checkpointer = checkpointer if checkpointer is not None else init_postgres_checkpointer()
        raw_agent = build_agent_graph(checkpointer=active_checkpointer)
        _compiled_agent = SafeCompiledAgent(raw_agent)
    return _compiled_agent
