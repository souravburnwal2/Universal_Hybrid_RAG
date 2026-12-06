import os
import sys
import unittest
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.db.postgres_checkpointer import init_postgres_checkpointer, resolve_db_url_with_fallback
from src.agent.graph import get_agent, build_agent_graph
from langchain_core.messages import HumanMessage

class TestNeonDBCheckpointer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not settings.DATABASE_URL and not settings.DATABASE_URL_POOLED:
            raise unittest.SkipTest("DATABASE_URL not configured in environment.")

    def test_01_dns_fallback_resolver(self):
        """Verifies that resolve_db_url_with_fallback safely handles NeonDB URLs."""
        url = settings.DATABASE_URL_POOLED or settings.DATABASE_URL
        resolved = resolve_db_url_with_fallback(url)
        self.assertIsNotNone(resolved)
        self.assertIn("postgresql://", resolved)

    def test_02_checkpointer_initialization(self):
        """Verifies PostgresSaver initializes and verifies tables in NeonDB."""
        checkpointer = init_postgres_checkpointer()
        self.assertIsNotNone(checkpointer)

    def test_03_multi_turn_neondb_persistence(self):
        """Tests that conversation turns are committed to NeonDB and retrieved in subsequent turns."""
        agent = get_agent()
        test_thread = f"neon_verify_{uuid.uuid4().hex[:8]}"
        cfg = {"configurable": {"thread_id": test_thread}}

        # Turn 1: Initial query
        resp1 = agent.invoke(
            {"messages": [HumanMessage(content="Hello!")]},
            config=cfg
        )
        self.assertIsNotNone(resp1)

        # Retrieve state directly from NeonDB
        state1 = agent.get_state(cfg)
        self.assertGreaterEqual(len(state1.values["messages"]), 2)

        # Turn 2: Follow-up query
        resp2 = agent.invoke(
            {"messages": [HumanMessage(content="What are our top products?")]},
            config=cfg
        )
        self.assertIsNotNone(resp2)

        # State should now hold all 4 messages
        state2 = agent.get_state(cfg)
        self.assertGreaterEqual(len(state2.values["messages"]), 4)

if __name__ == "__main__":
    unittest.main()
