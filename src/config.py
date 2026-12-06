import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    # App Config
    APP_NAME: str = "Retail Hybrid Agentic Assistant"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # LLM Provider Config (OpenAI primary)
    OPENAI_API_KEY: str = Field(default="", description="API Key for OpenAI")
    OPENAI_MODEL: str = Field(default="gpt-4o-mini", description="Model name on OpenAI (e.g. gpt-4o-mini or gpt-4o)")
    OPENAI_EMBEDDING_MODEL: str = Field(default="text-embedding-3-small", description="OpenAI embedding model")
    TEMPERATURE: float = 0.0

    # Optional fallback provider
    GROQ_API_KEY: str = Field(default="", description="Optional API Key for Groq Cloud")
    GROQ_MODEL: str = Field(default="llama-3.1-8b-instant", description="Model name on Groq")

    # Paths
    BASE_PATH: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "Data"
    DUCKDB_PATH: Path = BASE_DIR / "analytics.duckdb"
    CHROMA_DIR: Path = BASE_DIR / "chroma_db"
    LOGS_DIR: Path = BASE_DIR / "logs"

    # Vector Retrieval Config
    CHROMA_COLLECTION_NAME: str = "retail_handbook"
    CHROMA_EXCEL_COLLECTION_NAME: str = "excel_free_text"
    MAX_DISTANCE_THRESHOLD: float = 1.2
    DEFAULT_TOP_K: int = 3
    CHUNK_SIZE: int = 600
    CHUNK_OVERLAP: int = 100

    # PostgreSQL Checkpointer (NeonDB)
    DATABASE_URL: str = Field(default="", description="PostgreSQL connection URL for LangGraph checkpoints")
    DATABASE_URL_POOLED: str = Field(default="", description="Pooled PostgreSQL connection URL for NeonDB")

    # Confident AI / DeepEval Observability
    CONFIDENT_AI_API_KEY: str = Field(default="", description="Confident AI API Key for DeepEval Observability and Tracing")
    CONFIDENT_API_KEY: str = Field(default="", description="Alias for Confident AI API Key")

    # LangSmith Observability & Evaluation
    LANGCHAIN_TRACING_V2: str = Field(default="true", description="Enable LangChain tracing v2")
    LANGCHAIN_API_KEY: str = Field(default="", description="LangSmith API Key")
    LANGSMITH_API_KEY: str = Field(default="", description="Alias for LangSmith API Key")
    LANGCHAIN_PROJECT: str = Field(default="retail-hybrid-rag", description="LangSmith project name")
    LANGCHAIN_ENDPOINT: str = Field(default="https://api.smith.langchain.com", description="LangSmith API Endpoint")

    # Amazon S3 / Floci Local AWS Emulator (optional archival for uploaded files)
    S3_BUCKET_NAME: str = Field(default="", description="Target S3 bucket for uploaded Excel/PDF archival")
    AWS_REGION: str = Field(default="us-east-1", description="AWS region")
    AWS_ENDPOINT_URL: str = Field(default="", description="Custom S3 endpoint (e.g. http://localhost:4566 for Floci)")
    AWS_ACCESS_KEY_ID: str = Field(default="", description="Optional AWS Access Key (IAM Role used on EC2)")
    AWS_SECRET_ACCESS_KEY: str = Field(default="", description="Optional AWS Secret Key (IAM Role used on EC2)")


    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()

# Propagate LangSmith tracing config to os.environ when an API key is provided
# (Works seamlessly both locally via .env and in deployment via env vars)
_langsmith_key = (
    os.environ.get("LANGCHAIN_API_KEY")
    or os.environ.get("LANGSMITH_API_KEY")
    or settings.LANGCHAIN_API_KEY
    or settings.LANGSMITH_API_KEY
)
if _langsmith_key and not _langsmith_key.startswith("your_"):
    os.environ.setdefault("LANGCHAIN_TRACING_V2", settings.LANGCHAIN_TRACING_V2 or "true")
    os.environ["LANGCHAIN_API_KEY"] = _langsmith_key
    os.environ["LANGSMITH_API_KEY"] = _langsmith_key
    os.environ.setdefault("LANGCHAIN_PROJECT", settings.LANGCHAIN_PROJECT)
    os.environ.setdefault("LANGCHAIN_ENDPOINT", settings.LANGCHAIN_ENDPOINT)
else:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

