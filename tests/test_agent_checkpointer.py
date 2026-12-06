import unittest
from unittest.mock import patch
from langchain_core.messages import AIMessage, HumanMessage

from src.agent.graph import get_agent, SafeCompiledAgent
from src.models.schemas import FinalAgentResponse

class TestAgentCheckpointer(unittest.TestCase):
    """
    Verifies that SafeCompiledAgent transparently injects thread_id configuration
    when omitted by callers, preventing checkpointer runtime crashes.
    """

    def test_safe_compiled_agent_default_config(self):
        agent = get_agent()
        self.assertIsInstance(agent, SafeCompiledAgent)
        
        # When config is None
        cfg_none = agent._ensure_config(None)
        self.assertEqual(cfg_none.get("configurable", {}).get("thread_id"), "default_session")

        # When config has custom thread_id
        cfg_custom = agent._ensure_config({"configurable": {"thread_id": "custom_thread_123"}})
        self.assertEqual(cfg_custom.get("configurable", {}).get("thread_id"), "custom_thread_123")

    def test_agent_invoke_without_config_no_crash(self):
        """agent.invoke() should succeed smoothly without requiring the caller to specify config."""
        mock_plan_msg = AIMessage(content='', tool_calls=[])
        mock_final_resp = FinalAgentResponse(
            summary="Hello! How can I assist you with analytics today?",
            data=None,
            recommended_actions=[]
        )

        with patch('src.agent.nodes.get_planner_llm') as mock_planner, \
             patch('src.agent.nodes.get_structured_llm') as mock_structured:

            mock_planner.return_value.invoke.return_value = mock_plan_msg
            mock_structured.return_value.invoke.return_value = mock_final_resp

            agent = get_agent()
            result = agent.invoke({"messages": [HumanMessage(content="hello")]})
            self.assertIn("messages", result)
            self.assertGreaterEqual(len(result["messages"]), 2)
            last_msg = result["messages"][-1]
            self.assertIn("Enterprise Data Assistant", last_msg.content)

    def test_multi_turn_retrieved_context_reset(self):
        """Turn 2 greeting should not inherit Turn 1's tool context or produce MsgPack warnings."""
        from unittest.mock import MagicMock
        mock_plan_tool = AIMessage(content='', tool_calls=[{'id': 'c1', 'name': 'execute_duckdb_query', 'args': {'query': 'SELECT 1'}}])
        mock_plan_empty = AIMessage(content='', tool_calls=[])

        resp_zipper = FinalAgentResponse(summary="There were 0 mentions of zipper.", data=None, recommended_actions=[])
        resp_greeting = FinalAgentResponse(summary="Hello! How can I help you today?", data=None, recommended_actions=[])

        with patch('src.agent.nodes.get_planner_llm') as mock_planner, \
             patch('src.agent.nodes.get_structured_llm') as mock_structured, \
             patch('src.agent.nodes.TOOL_MAP') as mock_tool_map:

            mock_tool = MagicMock()
            mock_tool.invoke.return_value = 'Count: 0'
            mock_tool_map.__contains__.return_value = True
            mock_tool_map.__getitem__.return_value = mock_tool

            agent = get_agent()
            thread_id = "test_thread_reset_verify"

            # Turn 1
            mock_planner.return_value.invoke.return_value = mock_plan_tool
            mock_structured.return_value.invoke.return_value = resp_zipper
            r1 = agent.invoke({'messages': [HumanMessage(content='How many returns for pillows?')]}, config={'configurable': {'thread_id': thread_id}})
            self.assertIn("0 mentions of zipper", r1["messages"][-1].content)

            # Turn 2
            mock_planner.return_value.invoke.return_value = mock_plan_empty
            mock_structured.return_value.invoke.return_value = resp_greeting
            r2 = agent.invoke({'messages': [HumanMessage(content='hii')]}, config={'configurable': {'thread_id': thread_id}})
            self.assertIn("Enterprise Data Assistant", r2["messages"][-1].content)
            self.assertNotIn("zipper", r2["messages"][-1].content)

if __name__ == "__main__":
    unittest.main()

