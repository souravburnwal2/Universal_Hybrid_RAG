import chromadb
from chromadb.utils import embedding_functions
from src.config import settings
from src.core.logging import logger

_chroma_client = None
_embedding_function = None

def get_embedding_function():
    global _embedding_function
    if _embedding_function is None:
        if settings.OPENAI_API_KEY:
            logger.info(f"Using OpenAI embedding model: {settings.OPENAI_EMBEDDING_MODEL}")
            _embedding_function = embedding_functions.OpenAIEmbeddingFunction(
                api_key=settings.OPENAI_API_KEY,
                model_name=settings.OPENAI_EMBEDDING_MODEL
            )
        else:
            logger.warning("OPENAI_API_KEY not found. Falling back to default local embedding model.")
            _embedding_function = embedding_functions.DefaultEmbeddingFunction()
    return _embedding_function

def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(settings.CHROMA_DIR))
    return _chroma_client

def get_handbook_collection():
    client = get_chroma_client()
    embedding_fn = get_embedding_function()
    return client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

def get_excel_free_text_collection():
    client = get_chroma_client()
    embedding_fn = get_embedding_function()
    return client.get_or_create_collection(
        name=settings.CHROMA_EXCEL_COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

def reset_excel_free_text_collection():
    """Deletes existing excel vector collection if present and initializes a fresh collection."""
    client = get_chroma_client()
    try:
        client.delete_collection(name=settings.CHROMA_EXCEL_COLLECTION_NAME)
        logger.info(f"Deleted previous ChromaDB collection '{settings.CHROMA_EXCEL_COLLECTION_NAME}' for fresh indexing.")
    except Exception:
        pass
    return get_excel_free_text_collection()

def reset_handbook_collection():
    """Deletes existing collection if present and initializes a fresh collection."""
    client = get_chroma_client()
    try:
        client.delete_collection(name=settings.CHROMA_COLLECTION_NAME)
        logger.info(f"Deleted previous ChromaDB collection '{settings.CHROMA_COLLECTION_NAME}' for fresh indexing.")
    except Exception:
        pass
    return get_handbook_collection()

def is_chroma_ready() -> bool:
    """Checks if ChromaDB exists and has indexed documents."""
    if not settings.CHROMA_DIR.exists():
        return False
    try:
        collection = get_handbook_collection()
        return collection.count() > 0
    except Exception as e:
        logger.warning(f"Chroma readiness check failed: {e}")
        return False

