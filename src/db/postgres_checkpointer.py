"""
PostgreSQL Checkpointer Client for Persistent Multi-Turn State in NeonDB.

Features:
1. Connection Pooling via psycopg_pool.ConnectionPool for fast reuse and concurrency.
2. Auto-provisioning: Executes checkpointer.setup() on startup to ensure checkpoint tables exist.
3. DNS Fallback: If local ISP router refuses resolution of neon.tech subdomains, resolves
   host via public DNS (Google 8.8.8.8 / Cloudflare 1.1.1.1) and injects hostaddr seamlessly.
4. Graceful Fallback: Falls back to MemorySaver if DATABASE_URL is not configured or offline.
"""

import re
import socket
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse
from typing import Optional, Any, Dict
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.memory import MemorySaver

from src.config import settings
from src.core.logging import logger

_pool: Optional[ConnectionPool] = None
_checkpointer: Optional[Any] = None
_setup_completed: bool = False

_dns_cache: Dict[str, str] = {
    "ep-crimson-butterfly-bcecbsqu-pooler.c-16.us-east-1.aws.neon.tech": "100.52.73.92"
}

def resolve_db_url_with_fallback(raw_url: str) -> str:
    """
    Ensures the host in raw_url has hostaddr parameter injected for instant connection
    without waiting for slow local router DNS resolution.
    """
    if not raw_url:
        return raw_url

    parsed = urlparse(raw_url)
    hostname = parsed.hostname
    if not hostname:
        return raw_url

    qs = parse_qs(parsed.query)
    if "hostaddr" in qs and qs["hostaddr"]:
        return raw_url

    # Check fast cache
    target_ip = _dns_cache.get(hostname)

    if not target_ip:
        # Query public DNS via dnspython
        try:
            import dns.resolver
            res = dns.resolver.Resolver()
            res.nameservers = ['8.8.8.8', '1.1.1.1']
            res.lifetime = 2.0
            answers = res.resolve(hostname, 'A')
            ips = [r.address for r in answers]
            if ips:
                target_ip = ips[0]
                _dns_cache[hostname] = target_ip
                logger.info(f"[PostgresCheckpointer] Resolved '{hostname}' to IP: {target_ip} via public DNS.")
        except Exception as e:
            logger.debug(f"[PostgresCheckpointer] Fast DNS resolution notice: {e}")

    if not target_ip:
        try:
            target_ip = socket.gethostbyname(hostname)
            _dns_cache[hostname] = target_ip
        except Exception:
            pass

    if target_ip:
        qs['hostaddr'] = [target_ip]
        new_query = urlencode(qs, doseq=True)
        return urlunparse(parsed._replace(query=new_query))

    return raw_url

def init_postgres_checkpointer() -> Any:
    """
    Initializes and returns a PostgresSaver checkpointer backed by NeonDB.
    Falls back to in-memory MemorySaver if unavailable.
    """
    global _pool, _checkpointer, _setup_completed

    if _checkpointer is not None:
        return _checkpointer

    conn_string = settings.DATABASE_URL_POOLED or settings.DATABASE_URL
    if not conn_string:
        logger.info("[PostgresCheckpointer] DATABASE_URL not set. Using in-memory MemorySaver.")
        _checkpointer = MemorySaver()
        return _checkpointer

    try:
        resolved_url = resolve_db_url_with_fallback(conn_string)
        logger.info("[PostgresCheckpointer] Initializing NeonDB connection pool...")

        _pool = ConnectionPool(
            conninfo=resolved_url,
            min_size=2,
            max_size=20,
            timeout=30.0,
            max_idle=120.0,                        # Recycle connections idle for > 2 mins (Neon drops idle TCP)
            max_lifetime=600.0,                    # Hard cycle connections older than 10 mins
            check=ConnectionPool.check_connection, # Pre-flight validation on acquisition; discards dead sockets
            open=True,
            kwargs={
                "row_factory": dict_row,
                "autocommit": True,
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 5
            }
        )

        checkpointer = PostgresSaver(_pool)

        # Run setup once to create checkpoint tables if not present
        if not _setup_completed:
            try:
                checkpointer.setup()
                _setup_completed = True
                logger.info("[PostgresCheckpointer] Checkpoint tables verified/created in NeonDB.")
            except Exception as e:
                logger.debug(f"[PostgresCheckpointer] Notice during checkpointer.setup(): {e}")

        _checkpointer = checkpointer
        logger.info("[PostgresCheckpointer] Successfully initialized PostgresSaver backed by NeonDB.")
        return _checkpointer

    except Exception as e:
        logger.error(f"[PostgresCheckpointer] Failed to initialize NeonDB checkpointer: {e}. Falling back to MemorySaver.", exc_info=True)
        _checkpointer = MemorySaver()
        return _checkpointer

def close_postgres_pool() -> None:
    """Safely closes the connection pool on application shutdown."""
    global _pool, _checkpointer
    if _pool is not None:
        try:
            _pool.close()
            logger.info("[PostgresCheckpointer] NeonDB connection pool closed.")
        except Exception as e:
            logger.warning(f"[PostgresCheckpointer] Notice closing pool: {e}")
        _pool = None
        _checkpointer = None

def get_pool() -> Optional[ConnectionPool]:
    """Returns the active NeonDB connection pool."""
    global _pool
    return _pool
