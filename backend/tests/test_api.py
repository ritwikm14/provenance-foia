from contextlib import asynccontextmanager

from fastapi.testclient import TestClient
from test_agent import FakeRelevance, FakeRetriever, FakeSupport, ScriptedLLM, analysis

import app.main as main
from app.agent import Resources, build_graph
from app.audit import AuditLog
from app.understanding import RequestAnalysis, RequestType


def make_client(tmp_path, script) -> TestClient:
    res = Resources(ScriptedLLM(script), FakeRetriever(), FakeSupport(), FakeRelevance())

    @asynccontextmanager
    async def lifespan(_):
        main.state["resources"] = res
        main.state["graph"] = build_graph(res, tmp_path / "cp.sqlite")
        main.state["audit"] = AuditLog(tmp_path / "audit.sqlite")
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


def test_review_flow_is_audited_and_final(tmp_path):
    a = analysis(RequestType.RECORDS, missing=["Date range"])
    with make_client(tmp_path, {RequestAnalysis: [a]}) as client:
        rid = client.post("/requests", json={"text": "Send me everything about Acme."}).json()[
            "request_id"
        ]
        assert client.get(f"/requests/{rid}").json()["review"]["status"] == "pending_review"
        edited = "Dear Requester,\nCall me at 617-555-0142.\nFOIA Office"
        r = client.post(
            f"/requests/{rid}/review", json={"reviewer": "ana", "action": "edit", "letter": edited}
        ).json()["review"]
        assert "617-555-0142" not in r["letter"] and r["redactions"][0]["kind"] == "phone"
        assert (
            client.post(
                f"/requests/{rid}/review", json={"reviewer": "ana", "action": "edit"}
            ).status_code
            == 422
        )
        ok = client.post(f"/requests/{rid}/review", json={"reviewer": "ana", "action": "approve"})
        assert ok.json()["review"]["final_letter"] == r["letter"]
        again = client.post(f"/requests/{rid}/review", json={"reviewer": "bo", "action": "reject"})
        assert again.status_code == 409
        (row,) = client.get("/requests").json()
        assert (row["request_id"], row["status"]) == (rid, "approved")
        actions = [e["action"] for e in client.get(f"/requests/{rid}/audit").json()["entries"]]
        assert actions == ["received", "proposed", "edited", "approved"]
        assert client.get("/audit/verify").json() == {
            "ok": True,
            "entries": 4,
            "first_bad_seq": None,
            "head": client.get(f"/requests/{rid}/audit").json()["entries"][-1]["hash"],
        }


def test_rejects_too_short_text_and_unknown_ids(tmp_path):
    with make_client(tmp_path, {}) as client:
        assert client.post("/requests", json={"text": "hi"}).status_code == 422
        assert client.get("/requests/req-missing").status_code == 404
