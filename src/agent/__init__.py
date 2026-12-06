def __getattr__(name):
    if name in ("build_agent_graph", "get_agent"):
        from src.agent.graph import build_agent_graph, get_agent
        return {"build_agent_graph": build_agent_graph, "get_agent": get_agent}[name]
    if name == "AgentState":
        from src.agent.state import AgentState
        return AgentState
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["build_agent_graph", "get_agent", "AgentState"]


