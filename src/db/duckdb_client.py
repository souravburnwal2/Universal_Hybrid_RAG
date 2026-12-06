import duckdb
import threading
from typing import List, Dict, Any, Optional
from contextlib import contextmanager
from src.config import settings
from src.core.logging import logger

_read_pool_lock = threading.Lock()
_write_lock = threading.Lock()
_shared_read_conn: Optional[duckdb.DuckDBPyConnection] = None

def get_shared_read_conn() -> duckdb.DuckDBPyConnection:
    """Returns or initializes the singleton read-only DuckDB connection."""
    global _shared_read_conn
    with _read_pool_lock:
        if _shared_read_conn is None:
            db_path = str(settings.DUCKDB_PATH)
            ext_dir = str(settings.BASE_PATH / ".duckdb_extensions")
            _shared_read_conn = duckdb.connect(
                db_path,
                read_only=True,
                config={"extension_directory": ext_dir}
            )
            try:
                _shared_read_conn.execute("LOAD fts;")
            except Exception:
                pass
            logger.info("[DuckDB] Initialized shared read-only connection pool.")
        return _shared_read_conn

def reset_duckdb_pool() -> None:
    """Closes and resets the shared read connection (call after write/ingestion)."""
    global _shared_read_conn
    with _read_pool_lock:
        if _shared_read_conn is not None:
            try:
                _shared_read_conn.close()
            except Exception:
                pass
            _shared_read_conn = None
            logger.info("[DuckDB] Shared read-only connection pool recycled.")

@contextmanager
def get_duckdb_conn(read_only: bool = False):
    """
    Context manager for DuckDB connections.
    For read_only=True, borrows an isolated cursor from the high-performance shared read pool.
    For read_only=False, creates an isolated direct write connection and refreshes the pool on exit.
    """
    db_path = str(settings.DUCKDB_PATH)
    ext_dir = str(settings.BASE_PATH / ".duckdb_extensions")

    if read_only:
        try:
            shared = get_shared_read_conn()
            cursor = shared.cursor()
            try:
                yield cursor
            finally:
                cursor.close()
            return
        except Exception as e:
            logger.warning(f"[DuckDB] Pool cursor error: {e}. Falling back to direct connection.")
            reset_duckdb_pool()

    # For write connections (read_only=False), close the shared read-only connection FIRST
    # because DuckDB forbids mixing read_only=True and read_only=False handles in the same process.
    if not read_only:
        with _write_lock:
            reset_duckdb_pool()
            conn = duckdb.connect(db_path, read_only=False, config={"extension_directory": ext_dir})
            try:
                try:
                    conn.execute("LOAD fts;")
                except Exception:
                    pass
                yield conn
            finally:
                conn.close()
        return

    # Direct read-only fallback
    conn = duckdb.connect(db_path, read_only=True, config={"extension_directory": ext_dir})
    try:
        try:
            conn.execute("LOAD fts;")
        except Exception:
            pass
        yield conn
    finally:
        conn.close()

def is_duckdb_ready() -> bool:
    """Checks if DuckDB file exists and can be queried."""
    if not settings.DUCKDB_PATH.exists():
        return False
    try:
        with get_duckdb_conn(read_only=True) as conn:
            conn.execute("SELECT 1")
            return True
    except Exception:
        return False

def is_duckdb_catalog_ready() -> bool:
    """Checks if DuckDB file exists and has tables registered in _table_catalog."""
    if not settings.DUCKDB_PATH.exists():
        return False
    try:
        with get_duckdb_conn(read_only=True) as conn:
            cnt = conn.execute("SELECT count(*) FROM _table_catalog").fetchone()[0]
            return cnt > 0
    except Exception:
        return False

def list_duckdb_tables() -> List[str]:
    """Returns a list of all user tables in the DuckDB database."""
    if not settings.DUCKDB_PATH.exists():
        return []
    try:
        with get_duckdb_conn(read_only=True) as conn:
            rows = conn.execute("SHOW TABLES").fetchall()
            return [r[0] for r in rows]
    except Exception as e:
        logger.error(f"[DuckDB] Error listing tables: {e}")
        return []

