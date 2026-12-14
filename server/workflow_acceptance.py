"""Advisory HTTP work samples. No agent, numerical oracle, or runtime certification."""
from __future__ import annotations

import argparse
import ast
import json
from itertools import product
import operator
from pathlib import Path
import re
import secrets
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from server.langgraph_read_acceptance import identity

CONTROLLER = """CKE Inkling 2 Mini, one physical core layer. Each of Q, K, V and FFN
mixes a prior-pass depth bank and prior output into a message m. The source x
and m drive a rank-64 projection and two tanh gates f (forget) and g (gain).
The controlled output is y=(1-f)*x+g*m. This is a forward controller."""
# See build_inkling2_cross_pass_v8.py and src/kernels/message_control_rows_checked.c.
Q4 = """CKE dequant_q4_0_block packs 32 weights into 16 bytes with scale d.
Byte b at index i holds lane i in the low nibble and i+16 in the high nibble.
Each value is (unsigned nibble minus 8) times d. Return lanes in that order."""
PROMPTS = {
    "summary": (160, """Summarize this engineering handoff in at most 45 words for the next shift.
Include Q4_K prefill, token count, measured ratio vs GGML, correctness, decision, owner and next action.
'Yesterday we thought about rolling back. Update from the Ryzen bench: Q4_K prefill,
1028 tokens, took 1.51x GGML time. Outputs matched exactly. The 2.5x guard passed.
We agreed to keep the change. Mira will profile activation quantization before tuning.
The earlier rollback proposal is obsolete. Lunch moved to Friday.'"""),
    "tools": (192, """Use read_benchmark exactly once to fetch Q4_K prefill at 1028 tokens.
From its result report the run ID and compute CKE milliseconds divided by GGML
milliseconds to two decimals. Return only JSON {"run_id":"...", "ratio":number}."""),
    "quant": (192, Q4 + """
Write Python def unpack(b, d): with exactly one return statement returning
a pair of arithmetic expressions. Use only b, d, integer literals, parentheses,
+ - * & >> % // and a comma. No explanation."""),
    "tests": (256, Q4 + """
Write 3 to 6 Python lines of the form assert unpack(b, d) == (low, high).
Use only literal numbers. Cover both extremes -8 and +7 before scaling,
zero after centering, asymmetric nibbles, a negative scale and a fractional
scale. These tests must detect reversed lanes, wrong bias and ignored scale.
No explanation."""),
    "docs": (1152, CONTROLLER + """
Write a concise Markdown developer note with ## Forward and ## Backward sections.
Explain the cross-pass inputs, all four ports and the gates. Derive the direct
gradients for upstream h, treating x,m,f,g as independent. Put dx=..., dm=...,
df=..., dg=... on separate lines using Python arithmetic. Explain why the full
gradient also needs a path through the gate network. Do not claim training support."""),
    "svg": (1450, CONTROLLER + """
Design a polished standalone SVG of the controller for one port, white canvas,
viewBox="0 0 960 360". Include an accessible title mentioning Inkling, a desc
explaining the loop, and four equal rounded, colored cards in a horizontal row.
Label them Prior bank, Message, Gates, Output in that order. Draw three horizontal
lines connecting the card edges at mid-height from left to right, with arrowheads
using polygons. Use exactly four rects, four text elements (text-anchor="middle",
font-size 16 to 24), three lines and three polygons. Center labels inside cards.
Use only flat svg, title, desc, rect, text, line, polygon elements, numeric
coordinates, explicit six-digit hex fill on cards, text and arrows and hex stroke on lines.
Use at least 4.5:1 label contrast, 20 units between cards and line ends within 18 units of the next card. No CSS, transforms, links or scripts. Return only SVG."""),
}
TOOL = {"type": "function", "function": {
    "name": "read_benchmark", "description": "Read a prefill timing record by dtype and token count.",
    "parameters": {"type": "object", "required": ["dtype", "tokens"],
                   "properties": {"dtype": {"type": "string"}, "tokens": {"type": "integer"}}}}}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def strict_json(text):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "ambiguous duplicate JSON key")
        return obj
    return json.loads(text, object_pairs_hook=unique)


def chat(endpoint, body):
    req = Request(endpoint + "/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=480) as response:
        return strict_json(response.read(1_000_000))


class Observation(ValueError):
    """A content or budget observation, independent of the HTTP contract."""

    def __init__(self, outcome, message):
        super().__init__(message)
        self.outcome = outcome


def run_task(name, model, send, trace):
    budget, prompt = PROMPTS[name]
    messages = [{"role": "user", "content": prompt}]

    def turn(finish):
        body = {"model": model, "messages": list(messages), "temperature": 0, "max_tokens": budget}
        if name == "tools":
            body["tools"] = [TOOL]
        trace.append({"request": body})
        response = send(body)
        trace[-1]["response"] = response
        check(response["model"] == model and len(response["choices"]) == 1, "wrong model or choice count")
        choice = response["choices"][0]

        msg = choice["message"]
        check(msg["role"] == "assistant", "wrong role")
        reason = choice["finish_reason"]
        if reason == "length":
            raise Observation("BUDGET_LIMITED", "output token limit reached")
        if finish == "tool_calls" and reason == "stop" and not msg.get("tool_calls"):
            raise Observation("TOOL_NOT_REQUESTED", "tool round trip untested")
        check(reason == finish, f"expected {finish}, got {reason}")
        return msg

    if name == "tools":
        msg = turn("tool_calls")
        check(isinstance(msg.get("tool_calls"), list) and len(msg["tool_calls"]) == 1,
              "expected exactly one structured benchmark call")
        call = msg["tool_calls"][0]
        check(call["type"] == "function" and isinstance(call["id"], str) and call["id"].strip(), "invalid tool id")
        fn = call["function"]
        args = strict_json(fn["arguments"])
        check(isinstance(args, dict), "invalid tool arguments object")
        if (fn["name"] != "read_benchmark" or type(args.get("tokens")) is not int or
                args != {"dtype": "Q4_K", "tokens": 1028}):
            raise Observation("OTHER_TOOL_REQUEST", "wrong benchmark lookup")
        # Synthetic record, fresh ID so a memorized reply cannot pass.
        record = {"run_id": secrets.token_hex(5), "cke_ms": 26 + secrets.randbelow(25), "ggml_ms": 25}
        messages.extend([msg, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(record)}])
    final = turn("stop")
    check(not final.get("tool_calls"), "unexpected tool request")
    text = final["content"].strip()
    check(text and len(text) <= 32000 and "\ufffd" not in text, "missing or corrupt response")
    fence = re.fullmatch(r"```\w*\s*\n(.*?)\n```", text, re.S)
    text = fence[1].strip() if fence else text
    try:
        if name == "tools":
            check(strict_json(text) == {"run_id": record["run_id"],
                                       "ratio": round(record["cke_ms"]/record["ggml_ms"], 2)},
                  "tool result not used correctly")
        else:
            GRADERS[name](text)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError,
            SyntaxError, RecursionError, ET.ParseError) as exc:
        raise Observation("REVIEW", str(exc)) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", action="store_true", help="unbound run, never certifies")
    parser.add_argument("--serving-sha")
    parser.add_argument("--session-sha")
    args = parser.parse_args()
    endpoint = f"http://127.0.0.1:{args.port}/v1"
    report = {"schema": "cke.workflows.v2", "diagnostic": args.diagnostic,
              "client": "direct_http", "agent": None, "numerical_parity": "NOT_TESTED",
              "runtime_correctness": "NOT_ASSESSED",
              "model": args.model, "status": "INCOMPLETE", "tasks": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=False)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    def verify():
        current = identity(endpoint)
        check(current["model"] == args.model and isinstance(current.get("server_instance_id"), str)
              and current["server_instance_id"].strip() and
              current["serving_identity"] == args.serving_sha and
              current["session_library_sha256"] == args.session_sha, "loaded bundle mismatch")
        return current

    try:
        if not args.diagnostic:
            check(all(re.fullmatch("[0-9a-f]{64}", s or "") for s in
                      [args.serving_sha, args.session_sha]), "supply both bundle hashes or use --diagnostic")
            report["identity"] = verify()
        save()
        for name in PROMPTS:
            row = report["tasks"][name] = {"trace": [], "exchange": "INCOMPLETE", "artifact": "NOT_ASSESSED"}
            start = time.monotonic()
            try:
                run_task(name, args.model, lambda body: chat(endpoint, body), row["trace"])
                row.update(exchange="COMPLETED", artifact="CHECKS_MET")
            except Observation as exc:
                row.update(exchange="COMPLETED", artifact=exc.outcome, note=str(exc))
            except HTTPError as exc:
                row["error"] = str(exc) + " " + exc.read(500).decode(errors="replace")
            except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError, HTTPException,
                    ArithmeticError, SyntaxError, RecursionError, ET.ParseError) as exc:
                row["error"] = str(exc) or type(exc).__name__
            row["elapsed_s"] = round(time.monotonic() - start, 3)
            print(name, row["exchange"], row["artifact"], row.get("error", row.get("note", "")), flush=True)
            save()
        if not args.diagnostic:
            report["identity_after"] = verify()
            check(report["identity_after"] == report["identity"], "server identity changed")
        ok = all(row["exchange"] == "COMPLETED" for row in report["tasks"].values())
        report["status"] = ("DIAGNOSTIC" if args.diagnostic else "RECORDED") if ok else "INCOMPLETE"
        return 0 if ok and not args.diagnostic else 1
    except (ValueError, KeyError, OSError, HTTPException) as exc:
        report["error"] = str(exc)
        print("workflow verification failed:", exc)
        return 1
    finally:
        save()


def require_facts(text, patterns):
    missing = [key for key, pattern in patterns.items() if not re.search(pattern, text, re.I)]
    check(not missing, "missing facts: " + ", ".join(missing))


def summary(text):
    check(len(text.split()) <= 45, "summary exceeds 45 words")
    check(not re.search(r"lunch|friday|faster|mismatch|failed|do not keep|did not match|not exact|"
                        r"roll(?:ing)? back (?:now|the change)", text, re.I), "contradiction or irrelevant detail")
    ratios = re.findall(r"(?<![.\d])(\d+(?:\.\d+)?)\s*[x×]", text, re.I)
    check(all(float(v) in (1.51, 2.5) for v in ratios), "conflicting measurement")
    check(not re.search(r"2\.5\s*[×x]\s*(?:the )?GGML|1\.51\s*[×x]\s*(?:guard|limit)", text, re.I),
          "measurement and guard exchanged")
    require_facts(text, {
        "workload": r"\bQ4_K\b", "phase": r"\bprefill\b", "tokens": r"\b1,?028\b",
        "relative time": r"\b1\.51\s*[x×]", "reference": r"\bGGML\b",
        "correctness": r"\b(?:exact|identical|match(?:ed|es|ing)?|parity)\b",
        "decision": r"\b(?:keep|kept|retain|retained|keeping)\b",
        "owner": r"\bMira\b", "action": r"\bprofil(?:e|ing)\b", "stage": r"activation quanti[sz]",
    })


# Interpret only bounded arithmetic. No eval, imports, loops, attributes or calls.
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.BitAnd: operator.and_, ast.RShift: operator.rshift, ast.Mod: operator.mod,
       ast.FloorDiv: operator.floordiv}


def arithmetic(node, values):
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 256:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -arithmetic(node.operand, values)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        a, b = arithmetic(node.left, values), arithmetic(node.right, values)
        result = OPS[type(node.op)](a, b)
        check(abs(result) <= 2**32, "arithmetic limit")
        return result
    raise ValueError("unsupported expression")


def reference(b, d):
    high, low = divmod(b, 16)
    return ((low - 8) * d, (high - 8) * d)


def quant(text):
    fn, = ast.parse(text).body
    check(isinstance(fn, ast.FunctionDef) and fn.name == "unpack" and
          ast.unparse(fn.args) == "b, d" and not fn.decorator_list and not fn.returns and
          not getattr(fn, "type_params", []), "expected def unpack(b, d)")
    stmt, = fn.body
    check(isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Tuple) and
          len(stmt.value.elts) == 2, "expected return pair")
    for d in (0.5, -2.0, 0.0, 0.03125):
        for b in range(256):
            actual = tuple(arithmetic(expr, {"b": b, "d": d}) for expr in stmt.value.elts)
            expected = reference(b, d)
            if actual != expected:
                raise ValueError(f"unpack({b}, {d}) returned {actual}, expected {expected}")


def tests(text):
    statements = ast.parse(text).body
    check(3 <= len(statements) <= 6, "expected 3 to 6 assertions")
    lanes, scales, caught = set(), set(), set()
    for stmt in statements:
        check(isinstance(stmt, ast.Assert) and stmt.msg is None and isinstance(stmt.test, ast.Compare)
              and len(stmt.test.ops) == 1 and isinstance(stmt.test.ops[0], ast.Eq), "expected assert equality")
        call = stmt.test.left
        check(isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "unpack"
              and not call.keywords, "expected unpack call")
        b, d = map(ast.literal_eval, call.args)
        check(type(b) is int and 0 <= b <= 255 and type(d) in (float, int) and abs(d) <= 65504, "invalid input")
        pair = stmt.test.comparators[0]
        check(isinstance(pair, ast.Tuple) and len(pair.elts) == 2, "expected literal pair")
        expected = tuple(map(ast.literal_eval, pair.elts))
        check(all(type(x) in (int, float) for x in expected) and expected == reference(b, d),
              f"test expects {expected} at b={b}, d={d}, oracle gives {reference(b, d)}")
        if d:
            lanes.update(reference(b, 1))
        scales.add(d)
        mutants = {"swap": expected[::-1], "bias": tuple(x + d for x in expected),
                   "scale": reference(b, 1)}
        caught.update(k for k, result in mutants.items() if result != expected)
    check({-8, 0, 7} <= lanes and min(scales) < 0 and any(d % 1 for d in scales), "missing boundary or scale")
    check(len(caught) == 3, "surviving mutants: " + str(sorted(set(mutants) - caught)))


def docs(text):
    forward, sep, backward = text.partition("## Backward")
    check("## Forward" in forward and sep, "missing Markdown sections")
    check(not re.search(r"(?:training|backpropagation) (?:is )?(?:fully )?supported", text, re.I),
          "unsupported training claim")
    require_facts(forward, {**{p: rf"\b{p}\b" for p in ("Q", "K", "V", "FFN", "tanh", "gain", "forget")},
                            "prior state": "prior|previous", "message": "message", "projection": r"\b64\b"})
    require_facts(backward, {"indirect path": "through|indirect|chain rule", "gates": "gate|controller"})
    lines = re.findall(r"(?m)^\s*`?(d[xmfg])\s*=\s*([^`\n]+)`?\s*$", backward)
    check(len(lines) == 4 and set(dict(lines)) == {"dx", "dm", "df", "dg"}, "missing or duplicate derivative")
    for key, formula in lines:
        expr = ast.parse(formula.strip(), mode="eval").body
        # Vary each independent input, including both signs of the tanh gates.
        for x, m, f, g, h in product((-2, 3), (-4, 1), (-.5, 0, .75), (-.25, .5), (-3, 0, 2)):
            expected = dict(dx=h*(1-f), dm=h*g, df=-h*x, dg=h*m)
            result = arithmetic(expr, dict(x=x, m=m, f=f, g=g, h=h))
            check(result == expected[key],
                  f"wrong {key} for x={x}, m={m}, f={f}, g={g}, h={h}: {result} vs {expected[key]}")


def luminance(color):
    check(re.fullmatch("#[a-fA-F0-9]{6}", color), "expected six-digit hex color")
    channels = [int(color[i:i+2], 16)/255 for i in (1, 3, 5)]
    return sum(w * (v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4)
               for v, w in zip(channels, (.2126, .7152, .0722)))


def svg(text):
    check(text.startswith("<svg") and not re.search(r"<!(?!--)", text) and "<?" not in text, "expected static SVG")
    root = ET.fromstring(text)
    ns = "{http://www.w3.org/2000/svg}"
    check(root.tag == ns+"svg" and root.attrib.get("viewBox") == "0 0 960 360" and
          root.get("width", "960") == "960" and root.get("height", "360") == "360" and
          set(root.attrib) <= {"viewBox", "width", "height"}, "wrong canvas")
    attrs = {"title": "", "desc": "", "rect": "x y width height rx ry fill stroke stroke-width",
             "text": "x y text-anchor font-size font-family font-weight fill",
             "line": "x1 y1 x2 y2 stroke stroke-width", "polygon": "points fill stroke stroke-width"}
    groups = {tag: [] for tag in attrs}
    for node in root:
        tag = node.tag.removeprefix(ns)
        check(tag in attrs and node.tag == ns+tag and not len(node) and
              set(node.attrib) <= set(attrs[tag].split()) and
              all("url" not in v.lower() for v in node.attrib.values()), "unsupported SVG element or attribute")
        if "stroke" in node.attrib:
            luminance(node.attrib["stroke"])
        check(0 < float(node.get("stroke-width", "1")) <= 8, "invalid stroke width")
        groups[tag].append(node)
    counts = {tag: len(nodes) for tag, nodes in groups.items()}
    check(counts == dict(title=1, desc=1, rect=4, text=4, line=3, polygon=3),
          f"wrong diagram structure: {counts}")
    check("inkling" in groups["title"][0].text.lower() and
          re.search("prior|previous|pass|loop", groups["desc"][0].text, re.I), "missing accessible loop description")
    cards = sorted(groups["rect"], key=lambda r: float(r.attrib["x"]))
    labels = sorted(groups["text"], key=lambda r: float(r.attrib["x"]))
    positions = []
    for card, label, word in zip(cards, labels, ("prior bank", "message", "gates", "output")):
        r, t = card.attrib, label.attrib
        x, y, w, h = (float(r[k]) for k in ("x", "y", "width", "height"))
        size = float(t["font-size"])
        check(0 <= x <= 960-w and 0 <= y <= 360-h and 60 <= h and float(r["rx"]) > 0,
              f"invalid card geometry for {word}: ({x}, {y}) to ({x+w}, {y+h}) on 960x360 canvas")
        check(label.text.strip().lower() == word and t["text-anchor"] == "middle" and
              16 <= size <= 24 and w >= .6*size*len(word) and
              abs(float(t["x"])-x-w/2) <= 3 and abs(float(t["y"])-y-h/2) <= .5*size, "label placement: "+word)
        check(list(root).index(label) > list(root).index(card), "card obscures label")
        dark, light = sorted((luminance(r["fill"]), luminance(t["fill"])))
        check((light+.05)/(dark+.05) >= 4.5, "low label contrast")
        positions.append((x, y+h/2, w, h))
    check(len({p[1:] for p in positions}) == 1, "cards must align")
    lines = sorted(groups["line"], key=lambda n: float(n.attrib["x1"]))
    arrows = []
    for node in groups["polygon"]:
        check(luminance(node.attrib["fill"]) < .7, "faint arrow")
        coords = list(map(float, re.split("[, ]+", node.attrib["points"].strip())))
        check(len(coords) == 6, "expected triangular arrowheads")
        arrows.append(sorted(zip(coords[::2], coords[1::2])))
    for (x, y, w, _), (end, *_), line, arrow in zip(positions, positions[1:], lines, sorted(arrows)):
        a = line.attrib
        check(end-x-w >= 20 and abs(float(a["x1"])-x-w) <= 3 and
              end-18 <= float(a["x2"]) <= end and abs(float(a["y1"])-y) <= 2 and
              abs(float(a["y2"])-y) <= 2 and luminance(a["stroke"]) < .7, "disconnected cards")
        (u, v), (s, t), (tip, mid) = arrow
        check(abs(tip-end) <= 4 and abs(mid-y) <= 2 and x+w <= u == s <= tip-4 and
              v < y < t and u <= float(a["x2"])+2, "misplaced arrowhead")


GRADERS = {"summary": summary, "quant": quant, "tests": tests, "docs": docs, "svg": svg}

if __name__ == "__main__":
    raise SystemExit(main())
