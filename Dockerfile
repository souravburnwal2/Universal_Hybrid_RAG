# Base Python 3.11 Slim Image (matches local runtime)
FROM python:3.11-slim

# Prevent Python from writing .pyc files & buffer stdout/stderr for real-time Docker logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install minimal system dependencies required by RapidOCR / OpenCV / PyMuPDF & healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (maximizes Docker layer caching)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy only production application code and seed Data/ (tests, golden_dataset, eval excluded via .dockerignore)
COPY src/ ./src/
COPY Data/ ./Data/
COPY main.py streamlit_app.py ./

# Ensure runtime directories exist
RUN mkdir -p /app/db /app/logs /app/chroma_db /app/.duckdb_extensions

# Expose FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

# Default command runs the FastAPI production server
# Override with: streamlit run streamlit_app.py --server.port=8501 --server.address=0.0.0.0
CMD ["uvicorn", "src.api.routes:app", "--host", "0.0.0.0", "--port", "8000"]
