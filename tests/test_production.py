# Standard unit test suite
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import settings
from src.db.duckdb_client import is_duckdb_catalog_ready, get_duckdb_conn
from src.db.chroma_client import is_chroma_ready, get_handbook_collection
from src.tools import all_tools
from src.agent.graph import build_agent_graph
from src.api.routes import app

def test_settings_loaded():
    assert settings.APP_NAME == "Retail Hybrid Agentic Assistant"
    assert settings.CHROMA_COLLECTION_NAME == "retail_handbook"

def test_duckdb_ready():
    assert is_duckdb_catalog_ready() is True
    with get_duckdb_conn(read_only=True) as conn:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        assert "_table_catalog" in tables
        assert len(tables) >= 2

def test_chroma_ready():
    assert is_chroma_ready() is True
    collection = get_handbook_collection()
    assert collection.count() > 0

def test_tools_registered():
    assert len(all_tools) == 4

def test_agent_graph_builds():
    graph = build_agent_graph()
    assert graph is not None

def test_api_app_initialized():
    assert app.title == settings.APP_NAME

if __name__ == "__main__":
    tests = [
        test_settings_loaded,
        test_duckdb_ready,
        test_chroma_ready,
        test_tools_registered,
        test_agent_graph_builds,
        test_api_app_initialized,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL: {t.__name__} - {e}")
            raise
    print(f"\nAll {passed}/{len(tests)} production tests passed successfully!")
