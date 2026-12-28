"""Append-only whole-request evidence, kept separate from projection microbenchmarks."""

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import sqlite3


def record(path, context, samples, status):
    payload = json.dumps(
        dict(context=context, steps=samples, status=status, time=datetime.now(timezone.utc).isoformat()),
        sort_keys=True,
        allow_nan=False,
    )
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS intellect4_requests_v1 (id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO intellect4_requests_v1 VALUES (?,?)",
            (hashlib.sha256(payload.encode()).hexdigest(), payload),
        )


def history(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        result = []
        for key, payload in db.execute("SELECT id,payload FROM intellect4_requests_v1 ORDER BY rowid"):
            row = json.loads(payload)
            steps = row["steps"]
            wall = sum(s["seconds"] for s in steps)
            result.append(
                dict(
                    id=key,
                    context=row["context"],
                    status=row["status"],
                    timestamp=row["time"],
                    steps=len(steps),
                    read_blocks=sum(s["read_blocks"] for s in steps),
                    peak_kib=max((s["rss_kib"] for s in steps), default=None),
                    average_busy_cores=sum(s["cpu"] for s in steps) / wall if wall else None,
                    steps_per_second=len(steps) / wall if wall and row["status"] == "matched" else None,
                )
            )
        return result
