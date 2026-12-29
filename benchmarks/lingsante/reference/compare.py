"""Compare free routing on the same first input, preserving per-layer measurements."""

import json
import sqlite3
from pathlib import Path

import torch


def read(fmt):
    records = [
        json.loads(line)
        for line in Path(fmt + ".log").read_text().splitlines()
        if line.startswith("{")
    ]
    if len(records) != 74 or [row.get("layer") for row in records[1:-1]] != list(
        range(72)
    ):
        raise ValueError("incomplete or multi-step log: " + fmt)
    path = Path(fmt + "-0.f32")
    if path.stat().st_size != 157184 * 4:
        raise ValueError(path)
    logits = torch.from_file(str(path), size=157184).double()
    if logits.topk(5).indices.tolist() != records[-1]["top"]:
        raise ValueError("stale logits: " + fmt)
    return records[0]["tokens"], records[1:-1], logits


if __name__ == "__main__":
    tokens, base, ref = read("fp8")
    with sqlite3.connect("comparison.sqlite3") as db:
        db.execute(
            "create table if not exists layers(format text,layer integer,seconds real,rms real,matches integer,ids text,primary key(format,layer))"
        )
        db.execute(
            "create table if not exists results(format text primary key,tokens text,top1 integer,top10_overlap integer,kl real,cosine real,expert_matches integer)"
        )
        for fmt in ["fp8", "iq1_s", "iq2_xxs", "iq3_xxs"]:
            prompt, layers, y = read(fmt)
            if prompt != tokens:
                raise ValueError("different inputs")
            overlap = 0
            for row, b in zip(layers, base):
                matches = sum(
                    len(set(i) & set(j))
                    for i, j in zip(row["ids"], b["ids"], strict=True)
                )
                overlap += matches
                db.execute(
                    "insert or replace into layers values(?,?,?,?,?,?)",
                    (
                        fmt,
                        row["layer"],
                        row["seconds"],
                        row["rms"],
                        matches,
                        json.dumps(row["ids"]),
                    ),
                )
            result = {
                "format": fmt,
                "tokens": json.dumps(tokens),
                "top1": y.argmax().item(),
                "top10_overlap": len(
                    set(ref.topk(10).indices.tolist())
                    & set(y.topk(10).indices.tolist())
                ),
                "kl": (ref.softmax(0) * (ref.log_softmax(0) - y.log_softmax(0)))
                .sum()
                .item(),
                "cosine": torch.cosine_similarity(ref, y, 0).item(),
                "expert_matches": overlap,
            }
            print(json.dumps(result))
            db.execute(
                "insert or replace into results values(?,?,?,?,?,?,?)",
                tuple(result.values()),
            )
