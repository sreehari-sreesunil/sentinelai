# SentinelAI API image. Slim on purpose: small download for Railway, less disk on the laptop.
FROM python:3.12-slim

# libgomp1 = OpenMP runtime; XGBoost needs it to run trees on several CPU threads.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, code second: Docker caches each layer, so editing code later does not
# re-download ~200 MB of libraries. Only a change to requirements-api.txt does.
COPY docker/requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY pyproject.toml README.md ./
COPY sentinel/ sentinel/
# --no-deps: the libraries above are the image's deps; don't pull full mlflow from pyproject.
RUN pip install --no-deps .

# Never run as root inside the container.
RUN useradd --create-home --uid 1000 app && mkdir -p /data/logs && chown app /data/logs
USER app

ENV SENTINEL_PREDICTION_LOG_PATH=/data/logs/predictions.jsonl
EXPOSE 8000
CMD ["uvicorn", "sentinel.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
