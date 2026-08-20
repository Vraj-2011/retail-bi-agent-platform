# Retail BI + Agent Platform -- API container
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (separate layer -- only rebuilds when
# requirements.txt actually changes, not on every code edit)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY agent/ ./agent/
COPY api/ ./api/
COPY models/eval_report.json ./models/eval_report.json

# The warehouse (.duckdb) and trained model weights (.pt/.pkl) are NOT
# baked into the image -- they're generated data/artifacts, not source
# code. Mount them as a volume at runtime, or run the pipeline scripts
# as part of your deployment/startup process. See docs/DEPLOYMENT.md.

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
