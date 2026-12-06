import os
import json
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Any, Dict, Optional
from src.config import settings

settings.LOGS_DIR.mkdir(parents=True, exist_ok=True)

BOT_LOG_FILE = settings.LOGS_DIR / "bot_activity.log"
RETRIEVAL_LOG_FILE = settings.LOGS_DIR / "retrieval_data.log"

def setup_logger(name: str = "RetailProductionLogger") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)

    if not logger.handlers:
        file_handler = RotatingFileHandler(
            BOT_LOG_FILE,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8"
        )
        file_formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s:%(filename)s:%(lineno)d]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger

logger = setup_logger()

def log_retrieval(source: str, query: str, retrieved_data: Any, metadata: Optional[Dict[str, Any]] = None) -> None:
    """
    Production audit log: Records full payloads retrieved from SQLite and ChromaDB.
    """
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "query": query,
        "metadata": metadata or {},
        "retrieved_data": retrieved_data
    }
    try:
        with open(RETRIEVAL_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, indent=2) + "\n" + "=" * 80 + "\n")
    except Exception as e:
        logger.error(f"Failed to write to retrieval audit log: {e}")

