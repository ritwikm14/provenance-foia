from contextlib import asynccontextmanager

from fastapi.testclient import TestClient
from test_agent import FakeRelevance, FakeRetriever, FakeSupport, ScriptedLLM, analysis

import app.main as main
from app.agent import Resources, build_graph
from app.understanding import RequestAnalysis, RequestType


def make_client(tmp_path, script) -> TestClient:
    res = Resources(ScriptedLLM(script), FakeRetriever(), FakeSupport(), FakeRelevance())

    @asynccontextmanager
    async def lifespan(_):
        main.state["resources"] = res
        main.state["graph"] = build_graph(res, tmp_path / "cp.sqlite")
        yield
        main.state.clear()

    main.app.router.lifespan_context = lifespan
    return TestClient(main.app)


def test_create_then_fetch_request(tmp_path):
    a = analysis(RequestType.RECORDS, missing=["Date range"])
    with make_client(tmp_path, {RequestAnalysis: [a]}) as client:
        created = client.post("/requests", json={"text": "Send me everything about Acme."})
        assert created.status_code == 200
        body = created.json()
        assert body["decision"] == "clarify"
        fetched = client.get(f"/requests/{body['request_id']}").json()
        assert fetched["clarification"] == body["clarification"]


def test_rejects_too_short_text_and_unknown_ids(tmp_path):
    with make_client(tmp_path, {}) as client:
        assert client.post("/requests", json={"text": "hi"}).status_code == 422
        assert client.get("/requests/req-missing").status_code == 404
