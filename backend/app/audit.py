"""Append-only, hash-chained audit log.

Each entry stores the SHA-256 of the previous entry's hash plus its own canonical content, so
editing or deleting any past entry breaks every hash after it, and verify() says where.
This makes tampering evident, not impossible: anyone who can rewrite the whole file can rebuild
the chain. Anchoring the latest hash somewhere else (a printed receipt, a git commit) closes that.
"""

import hashlib
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

GENESIS = "0" * 64


class AuditEntry(BaseModel):
    seq: int
    ts: str
    request_id: str
    actor: str
    action: str
    payload: dict
    prev_hash: str
    hash: str


def entry_hash(
    prev_hash: str, ts: str, request_id: str, actor: str, action: str, payload: dict
) -> str:
    content = json.dumps(
        {
            "prev": prev_hash,
            "ts": ts,
            "request_id": request_id,
            "actor": actor,
            "action": action,
            "payload": payload,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS audit (seq INTEGER PRIMARY KEY, ts TEXT, request_id TEXT,"
            " actor TEXT, action TEXT, payload TEXT, prev_hash TEXT, hash TEXT)"
        )
        self._db.commit()

    def append(self, request_id: str, actor: str, action: str, payload: dict) -> AuditEntry:
        with self._lock:
            row = self._db.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
            prev = row[0] if row else GENESIS
            ts = datetime.now(UTC).isoformat(timespec="milliseconds")
            h = entry_hash(prev, ts, request_id, actor, action, payload)
            cur = self._db.execute(
                "INSERT INTO audit (ts, request_id, actor, action, payload, prev_hash, hash)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (ts, request_id, actor, action, json.dumps(payload, ensure_ascii=False), prev, h),
            )
            self._db.commit()
            return AuditEntry(
                seq=cur.lastrowid,
                ts=ts,
                request_id=request_id,
                actor=actor,
                action=action,
                payload=payload,
                prev_hash=prev,
                hash=h,
            )

    def _rows(self, where: str = "", args: tuple = ()) -> list[AuditEntry]:
        rows = self._db.execute(
            "SELECT seq, ts, request_id, actor, action, payload, prev_hash, hash FROM audit"
            f" {where} ORDER BY seq",
            args,
        ).fetchall()
        return [
            AuditEntry(
                seq=r[0],
                ts=r[1],
                request_id=r[2],
                actor=r[3],
                action=r[4],
                payload=json.loads(r[5]),
                prev_hash=r[6],
                hash=r[7],
            )
            for r in rows
        ]

    def entries(self, request_id: str | None = None) -> list[AuditEntry]:
        return self._rows("WHERE request_id = ?", (request_id,)) if request_id else self._rows()

    def verify(self) -> dict:
        """{"ok": bool, "entries": n, "first_bad_seq": seq or None, "head": latest hash}."""
        prev = GENESIS
        entries = self._rows()
        for e in entries:
            expected = entry_hash(prev, e.ts, e.request_id, e.actor, e.action, e.payload)
            if e.prev_hash != prev or e.hash != expected:
                return {"ok": False, "entries": len(entries), "first_bad_seq": e.seq, "head": None}
            prev = e.hash
        return {"ok": True, "entries": len(entries), "first_bad_seq": None, "head": prev}
