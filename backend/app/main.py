"""HTTP API. Run (from backend/):  uv run uvicorn app.main:app --port 8000"""

import threading
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import Resources, build_graph, run_request
from app.audit import AuditLog
from app.config import settings
from app.review import ReviewAction, ReviewError, apply_review, open_review, review_state

state: dict = {}
# One GPU: run one request at a time; parallel LLM calls would only slow each other down.
_gpu_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    resources = Resources.load()
    state["resources"] = resources
    state["graph"] = build_graph(resources)
    state["audit"] = AuditLog(settings.audit_db)
    yield
    state.clear()


app = FastAPI(title="Provenance", description="Grounded FOIA review agent", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class NewRequest(BaseModel):
    text: str = Field(min_length=10, max_length=5000)


def _config(request_id: str) -> dict:
    return {"configurable": {"thread_id": request_id}}


def _values(request_id: str) -> dict:
    snapshot = state["graph"].get_state(_config(request_id))
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="unknown request")
    return snapshot.values


@app.post("/requests")
def create_request(body: NewRequest) -> dict:
    request_id = f"req-{uuid.uuid4().hex[:12]}"
    with _gpu_lock:
        result = run_request(state["graph"], request_id, body.text)
    review = open_review(state["audit"], request_id, body.text, result)
    return {"request_id": request_id, **result, "review": review.model_dump()}


@app.get("/requests")
def list_requests(limit: int = 50) -> list[dict]:
    """Most recent first: id, when received, review status, and the start of the request."""
    log = state["audit"]
    received = [e for e in log.entries() if e.action == "received"][-limit:]
    rows = []
    for e in reversed(received):
        values = state["graph"].get_state(_config(e.request_id)).values or {}
        review = review_state(log, e.request_id)
        rows.append(
            {
                "request_id": e.request_id,
                "received": e.ts,
                "status": review.status,
                "decision": review.decision,
                "department": (values.get("analysis") or {}).get("department"),
                "preview": (values.get("text") or "")[:160],
            }
        )
    return rows


@app.get("/requests/{request_id}")
def get_request(request_id: str) -> dict:
    values = _values(request_id)
    review = review_state(state["audit"], request_id)
    return {"request_id": request_id, **values, "review": review.model_dump()}


@app.post("/requests/{request_id}/review")
def review_request(request_id: str, body: ReviewAction) -> dict:
    _values(request_id)
    try:
        review = apply_review(state["audit"], request_id, body)
    except ReviewError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"request_id": request_id, "review": review.model_dump()}


@app.get("/requests/{request_id}/audit")
def request_audit(request_id: str) -> dict:
    return {
        "request_id": request_id,
        "entries": [e.model_dump() for e in state["audit"].entries(request_id)],
    }


@app.get("/audit/verify")
def verify_audit() -> dict:
    return state["audit"].verify()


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
