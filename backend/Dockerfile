# Provenance API. The LLM runs in Ollama outside this container (see docker-compose.yml);
# everything else (search index, reranker, NLI and embedding models) is baked into the image.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 HF_HOME=/opt/hf PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY app ./app
COPY scripts ./scripts
COPY data/corpus ./data/corpus
COPY data/SOURCES.md ./data/SOURCES.md
RUN uv sync --locked --no-dev

# Build the BM25 + FAISS index from the committed corpus and fetch the small models now,
# so the container starts without network access.
RUN uv run python scripts/ingest.py \
 && uv run python -c "from sentence_transformers import CrossEncoder; from app.config import settings; [CrossEncoder(m) for m in (settings.rerank_model, settings.nli_model)]"

ENV HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
