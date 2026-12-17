"""Replay both word orders over the real loopback Chat Completions route."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen
from version.v8.examples.mixed_agreement import VOCAB


def replay(folder, port):
    results = []
    for variant in ("test", "front"):
        for row in json.loads((folder / f"{variant}-5.json").read_text()):
            data = dict(
                model="mixed-agreement",
                messages=[dict(role="user", content=row["text"])],
                temperature=0,
                max_tokens=1,
            )
            req = Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(data).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=30) as response:
                observed = json.load(response)["choices"][0]["message"]["content"]
            if observed != VOCAB[row["prediction"]]:
                raise RuntimeError(row["text"])
            results.append(
                dict(
                    variant=variant,
                    input=row["text"],
                    observed=observed,
                    expected=VOCAB[row["target"]],
                )
            )
    if len(results) != 288:
        raise RuntimeError("Incomplete suite")
    (folder / "http.json").write_text(json.dumps(results, indent=2))
    for variant in ("test", "front"):
        print(
            variant,
            sum(r["observed"] == r["expected"] for r in results if r["variant"] == variant),
            "/144",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--port", type=int, default=18397)
    args = p.parse_args()
    replay(args.folder, args.port)
