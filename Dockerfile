# Retail BI + Agent Platform -- API container
#
# This image is self-contained: it runs the ENTIRE data pipeline (data
# generation, cleaning, warehouse build, feature engineering, model
# training) during the build itself, so the resulting container has
# real data and a real trained model baked in -- no external volume
# mount needed. This matters specifically for platforms like Render's
# free tier, which don't support mounting a local machine's filesystem
# into a deployed container the way `docker run -v` does locally.
#
# Tradeoff worth being able to explain: this makes the image larger and
# the build slower (the pipeline genuinely runs, including LSTM training)
# versus a "real" production setup where data lives in an external
# warehouse the container connects to at runtime. For a portfolio
# deployment demonstrating the full pipeline works end-to-end, baking it
# in is the pragmatic, honest choice -- just don't present it as how a
# large-scale production system would actually be architected.
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (separate layer -- only rebuilds when
# requirements.txt actually changes, not on every code edit).
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy all application code
COPY etl/ ./etl/
COPY models/ ./models/
COPY agent/ ./agent/
COPY api/ ./api/
COPY scripts/ ./scripts/

# Run the full pipeline at BUILD time so the image is self-contained.
# Using a reduced row count (200,000 instead of 1,000,000) to keep the
# build fast and the resulting image a reasonable size for a free-tier
# deploy -- still large enough to be a genuine, non-trivial dataset with
# real seasonality and data quality issues, just faster to build than
# the full-scale local version used for the resume-quality eval numbers.
RUN python etl/generate_data.py --target-rows 200000 && \
    python etl/clean.py && \
    python etl/load_to_warehouse.py && \
    python models/build_forecast_features.py && \
    python models/train_forecast_model.py

# Render (and most PaaS platforms) inject the port to listen on via the
# PORT environment variable rather than a fixed port -- defaulting to
# 8000 here so `docker run` still works unchanged for local testing.
ENV PORT=8000
EXPOSE 8000

# A standalone script instead of an inline command on purpose -- inline
# HEALTHCHECK commands with nested quotes (needed to read PORT) are a
# common source of silent, hard-to-debug Docker breakage.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python scripts/healthcheck.py

# Using shell form (not exec form) so $PORT is actually expanded by the
# shell at container start -- exec form (CMD ["uvicorn", ...]) would pass
# the literal string "$PORT" to uvicorn instead of its value, a common
# and easy-to-miss Docker gotcha.
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
