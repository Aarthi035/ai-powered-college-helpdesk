# Smart College Helpdesk — production image.
# A single gunicorn worker with threads: the LangGraph graph, the Chroma policy
# index and the in-memory rate limiter are all process-local, so scaling out
# would need a shared RATELIMIT_STORAGE_URI and a shared database.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# curl is only used by the container health check.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as a non-root user and pre-create the writable data directory.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p instance \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

# Seed demo data once (only when the database does not exist yet), then serve.
CMD ["sh", "-c", "if [ ! -f instance/helpdesk.db ]; then python seed.py; fi; exec gunicorn -w 1 -k gthread --threads 8 --timeout 120 -b 0.0.0.0:${PORT} app:app"]
