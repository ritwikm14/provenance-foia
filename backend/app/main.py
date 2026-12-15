"""HTTP API. Run (from backend/):  uv run uvicorn app.main:app --port 8000"""

import threading
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent import Resources, build_graph, run_request
from app.config import settings

state: dict = {}
# One GPU: run one request at a time; parallel LLM calls would only slow each other down.
_gpu_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    resources = Resources.load()
    state["resources"] = resources
    state["graph"] = build_graph(resources)
    yield
    state.clear()


app = FastAPI(title="Provenance", description="Grounded FOIA review agent", lifespan=lifespan)


class NewRequest(BaseModel):
    text: str = Field(min_length=10, max_length=5000)


def _config(request_id: str) -> dict:
    return {"configurable": {"thread_id": request_id}}


@app.post("/requests")
def create_request(body: NewRequest) -> dict:
    request_id = f"req-{uuid.uuid4().hex[:12]}"
    with _gpu_lock:
        result = run_request(state["graph"], request_id, body.text)
    return {"request_id": request_id, **result}


@app.get("/requests/{request_id}")
def get_request(request_id: str) -> dict:
    snapshot = state["graph"].get_state(_config(request_id))
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="unknown request")
    return {"request_id": request_id, **snapshot.values}


@app.get("/health")
def health() -> dict:
    res: Resources = state["resources"]
    try:
        models = res.llm.available_models()
        llm_ok = settings.llm_model in models
    except Exception:
        llm_ok = False
    return {
        "llm_model": settings.llm_model,
        "llm_available": llm_ok,
        "index": res.retriever.manifest,
    }
