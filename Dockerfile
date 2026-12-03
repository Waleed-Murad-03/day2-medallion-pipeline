# One image for both the pipeline job and the API (they share the same code).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ app/
COPY ml/ ml/
COPY pipeline/ pipeline/

# Run as a non-root user; it owns the model folder so training can write to it.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data/sample \
    && chown -R appuser /app/ml/artifacts
USER appuser

EXPOSE 8000

# Default: serve the API. The pipeline service overrides this command.
CMD ["fastapi", "run", "app/main.py", "--host", "0.0.0.0", "--port", "8000"]
