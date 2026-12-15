"""Report pinned publisher declarations separately from CKE implementation evidence.

Offline by default. Use --fetch to recheck declarations against the pinned publisher
revisions. The independent audit_mtp_sources.py checks actual draft headers.
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from html import escape
from http.client import IncompleteRead
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from version.v8.scripts.multimodal_contract_v8 import declarations, precision
from version.v8.scripts.strict_json_v8 import load_unique_json

REGISTRY = ROOT / "version/v8/regression"
PAGE = ROOT / "docs/site/_pages/v8-vision-mtp-audit.html"
# Related implementations only. A family match never proves a checkpoint works.
EVIDENCE = {
    "Gemma 4 profile": "version/v8/parity_profiles/vision/gemma4_llamacpp_v1.json",
    "Qwen3-VL profile": "version/v8/parity_profiles/vision/qwen3vl_llamacpp_v1.json",
    "Qwen3.6 profile": "version/v8/parity_profiles/vision/qwen36vl_llamacpp_v1.json",
    "Super-VL image prefix": "tests/test_v8_super_vl.py",
    "Nano v2 tile": "server/vision_nemotron.py",
    "Docling stack": "tests/test_v8_granite_docling_vision_stack.py",
    "Instella stages": "tests/test_v8_instella_vl_checked.py",
}


def implementation(repo, kind):
    if (
        repo == "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
        and kind == "nemotron_h_omni"
    ):
        return "Super-VL image prefix"
    if repo.startswith("google/gemma-4-") and kind == "gemma4":
        return "Gemma 4 profile"
    if kind in {"qwen3_vl", "qwen3_vl_moe"}:
        return "Qwen3-VL profile"
    if repo.startswith("Qwen/Qwen3.6-"):
        return "Qwen3.6 profile"
    return {
        "NemotronH_Nano_VL_V2": "Nano v2 tile",
        "granite_docling": "Docling stack",
        "instellavl": "Instella stages",
    }.get(kind)


def signature(config):
    signals = declarations(config)
    return [
        config.get("model_type"),
        precision(config),
        signals["vision"],
        signals["draft"],
        signals["steps"],
    ]


def recheck(row):
    repo, rev, kind, dtype, visual, draft, steps = row
    url = (
        f"https://huggingface.co/api/models/{repo}/revision/{rev}"
        if kind == "pipeline"
        else f"https://huggingface.co/{repo}/resolve/{rev}/config.json"
    )
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as r:
                data = json.load(r)
            break
        except (URLError, TimeoutError, ConnectionError, IncompleteRead):
            if attempt == 2:
                raise
            sleep(2**attempt)
    actual = (
        [
            kind,
            "unavailable",
            data["pipeline_tag"] == "image-text-to-text",
            "unknown",
            None,
        ]
        if kind == "pipeline"
        else signature(data)
    )
    if actual != [kind, dtype, visual, draft, steps]:
        raise ValueError(f"publisher declaration changed for {repo}")


def inspect(rows, pins, fetch=False):
    contracts = {p["repo"]: p for p in pins}
    if len(contracts) != len(pins):
        raise ValueError("duplicate draft pin")
    seen = set()
    for repo, rev, kind, dtype, visual, draft, steps in rows:
        if (
            not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
            or repo in seen
            or not re.fullmatch("[a-f0-9]{40}", rev)
        ):
            raise ValueError(f"invalid or duplicate source {repo}")
        if (
            type(visual) is not bool
            or not isinstance(kind, str)
            or not isinstance(dtype, str)
            or draft
            not in {"declared", "disabled", "assistant", "lilicorr", "unspecified", "unknown"}
            or (draft == "unknown") != (kind == "pipeline")
            or (draft == "declared" and (type(steps) is not int or steps <= 0))
            or (draft == "disabled" and (type(steps) is not int or steps != 0))
            or (draft not in {"declared", "disabled"} and steps is not None)
        ):
            raise ValueError(f"invalid publisher declaration for {repo}")
        seen.add(repo)
        contract = contracts.get(repo)
        if contract and (contract["revision"] != rev or contract["model_type"] != kind):
            raise ValueError(f"stale draft pin for {repo}")
        if draft in {"declared", "assistant", "lilicorr"} and not contract:
            raise ValueError(f"missing MTP pin for {repo}")
        if contract:
            for key, value in contract.get("settings", {}).items():
                if key.split(".")[-1] in {
                    "num_nextn_predict_layers",
                    "mtp_num_hidden_layers",
                    "num_mtp_layers",
                } and (type(value) is not int or value != steps):
                    raise ValueError(f"stale draft depth for {repo}")
        companion = repo + "-assistant" if repo + "-assistant" in contracts else None
        path = implementation(repo, kind) if visual else None
        if path and not (ROOT / EVIDENCE[path]).is_file():
            raise ValueError(f"missing implementation evidence for {repo}")
        yield {
            "repo": repo,
            "revision": rev,
            "model_type": kind,
            "precision": dtype,
            "vision": visual,
            "draft": draft,
            "steps": steps,
            "related_vision": path,
            "assistant": companion,
            "pinned_tensors": contract["tensors"] if contract else None,
            "joint_execution": "unverified" if visual else "not_applicable",
        }
    if contracts.keys() - seen:
        raise ValueError("MTP releases missing from vision audit")
    if fetch:
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(recheck, rows))


def summary(results):
    visual = [r for r in results if r["vision"]]
    return {
        "releases": len(results),
        "configs": sum(r["model_type"] != "pipeline" for r in results),
        "vision_candidates": len(visual),
        "vision_by_tag_only": sum(r["model_type"] == "pipeline" for r in visual),
        "related_implementation": sum(bool(r["related_vision"]) for r in visual),
        "without_identified_route": sum(not r["related_vision"] for r in visual),
        "vision_native_mtp": sum(r["draft"] == "declared" for r in visual),
        "vision_assistant": sum(bool(r["assistant"]) for r in visual),
        "draft_contracts": sum(bool(r["pinned_tensors"]) for r in results),
    }


def page(results):
    counts = summary(results)
    breakdown = []
    for publisher in sorted({r["repo"].split("/")[0] for r in results}):
        group = summary([r for r in results if r["repo"].startswith(publisher + "/")])
        breakdown.append(
            f"<tr><th>{escape(publisher)}</th>"
            + "".join(
                f"<td>{group[key]}</td>"
                for key in (
                    "vision_candidates",
                    "vision_by_tag_only",
                    "related_implementation",
                    "without_identified_route",
                    "vision_native_mtp",
                    "vision_assistant",
                )
            )
            + "</tr>"
        )
    lines = [
        """<!-- TITLE: Vision and MTP checkpoint audit -->
<!-- NAV: architecture-links -->
<h1>Vision and multi-token prediction audit</h1>
<p>15 December 2026. This inventory counts publisher repositories, including
separate precision variants. It samples CKE model families. It cannot establish
performance or image-to-answer accuracy.</p>""",
        f"""<p>Of {counts["releases"]} pinned releases, {counts["configs"]} had readable configurations.
{counts["vision_candidates"]} are vision candidates, including {counts["vision_by_tag_only"]} identified
only by a publisher pipeline tag. {counts["related_implementation"]} have a related profile or component.
{counts["without_identified_route"]} have no identified route in this inventory.
{counts["vision_native_mtp"]} vision configurations declare native draft layers and
{counts["vision_assistant"]} have a separate pinned assistant. None has a recorded joint image and MTP certification here.</p>""",
        """<h2>Vision candidates by publisher</h2>
<table><thead><tr><th>Publisher</th><th>Vision</th><th>Tag only</th><th>Related component</th>
<th>No route identified</th><th>Native draft</th><th>Assistant</th></tr></thead><tbody>""",
        *breakdown,
        """</tbody></table>
<h2>How to read the evidence</h2>
<p>The Lightning 30B BF16 and NVFP4 configurations declare one draft step and no vision tower.
Super-VL is a separate checkpoint with a nested language model. Its NVFP4 LiLiCorr
companion is a standalone draft. The qwen3 model type alone cannot identify that architecture. The Nano v2 implementation
covers a specific tile contract. It cannot establish compatibility with Super-VL or Bolt.</p>
<p>Qwen3-VL, Qwen3.6 and Gemma 4 have scoped profiles. Consult the
<a href="v8-vision-status.html">vision status page</a> for known numerical issues.
A related profile does not cover every size, MoE layout or quantization. Cohere Compass has
a separate <a href="https://github.com/C-Kernel-Engine/C-Kernel-Engine/blob/main/version/v8/circuits/cohere_compass_vision.json">vision circuit</a>.
It does not validate Command A or Aya. Kimi-VL needs MoonViT and a media bridge.
GLM vision checkpoints require their own encoder and position policy.</p>
<p>Precision is the advertised checkpoint encoding. The bridge reads typed FP32, FP16 and
BF16 outputs. Packed weights require their own kernels. Packed activations require an explicit
conversion before they can enter the decoder. A dash indicates no identified matching route
or draft pin. Unspecified draft counts are inconclusive. Audio and diffusion drafts are separate
from text MTP.</p>
<h2>Real-weight checks</h2>
<p>Super-VL BF16 uses a <a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/modeling_nemotron_h_omni.py">final LayerNorm when MTP is present</a>.
Generated C applies it before packing 2×2 spatial blocks. A seeded 1024 × 1280 BF16 feature tile
and five released projector tensors produced 256 × 4096 decoder embeddings. Against PyTorch CPU
the relative L2 error was 0.000226, RMSE 0.00348 and peak absolute difference 1.0.
This first comparison isolates the projector.</p>
<p>A second test starts with a fixed 512 × 512 RGB gradient and checkerboard. It reads 387 BF16
RADIO parameters and the five projector tensors. The generated patch, position, encoder and
projector stages run under Python orchestration. Input normalization and patch packing,
position interpolation and prefix-token assembly use the host. The FP32 encoder uses ten
class and register tokens and half-pixel interpolation. The projector consumes BF16 spatial
features. All 32 block outputs were compared to independent PyTorch FP32 math. The highest
relative L2 error was 0.00000121 or less. The final 256 × 4096 prefix had relative L2 error
0.000896, RMSE 0.000355 and maximum absolute error 0.03125. This tests a single tile.
Multi-image, dynamic resolution, video, language decoding and MTP verification remain open.</p>
<p>Use the pinned BF16 checkpoint directory with config.json, the Safetensors index
and shards 61 through 63. The test verifies tensor digests.</p>
<pre><code>export CK_SUPER_VL_PROJECTOR=/path/to/pinned-checkpoint
export CK_SUPER_VL_RADIO="$CK_SUPER_VL_PROJECTOR"
CK_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m pytest -qs tests/test_v8_super_vl.py</code></pre>
<p>Instella-VL-1B passed a red-image replay with FP16 checkpoint weights on the i7-14700T.
The host and standalone C paths produced identical bytes for 1,176 visual rows and the same
answer and stop IDs (10252, 50279). Both returned “Red”. The combined four-test run took
1,693 seconds, including setup. This single fixture checks replay consistency.</p>
<pre><code>CK_INSTELLA_VL_CHECKPOINT=/path/to/Instella-VL-1B python -m pytest -q tests/test_v8_instella_vl_cpu.py</code></pre>
<p>Granite Docling V2 fails all three released encoder cases on the i7-14700T.
The connected receipt coarse prefix has a maximum absolute error of 0.71875 against
PyTorch CPU flash attention, above the 0.25 bound. Replaying the connector alone on
reference inputs gives 0.0078125. The encoder needs further work before enabling this path.</p>
<h2>Reproduce</h2>
<pre><code>python scripts/audit_vision_mtp.py --check
python scripts/audit_vision_mtp.py --fetch
python scripts/audit_mtp_sources.py --fetch</code></pre>
<p>The first check works offline. The other two retrieve publisher metadata. Header signatures
check tensor names, shapes, storage and byte lengths. A matching signature does not establish that
a generated verifier can consume image-conditioned states. Require an independent prefix oracle,
ordinary versus speculative output equality, rejection recovery and per-token stopping before enabling it.</p>
<h2>Publisher inventory</h2>
<table><thead><tr><th>Checkpoint</th><th>Encoding</th><th>Vision declared</th><th>Related CKE evidence</th><th>Draft declaration</th><th>Pinned draft tensors</th></tr></thead><tbody>""",
    ]
    for r in results:
        path = r["related_vision"]
        evidence = (
            f'<a href="https://github.com/C-Kernel-Engine/C-Kernel-Engine/blob/main/{EVIDENCE[path]}">{path}</a>'
            if path
            else "—"
        )
        link = f"https://huggingface.co/{r['repo']}/tree/{r['revision']}"
        vision = (
            ("Tag only" if r["model_type"] == "pipeline" else "Yes")
            if r["vision"]
            else "No signal"
        )
        draft = (
            (str(r["steps"]) + (" step" if r["steps"] == 1 else " steps"))
            if r["draft"] == "declared"
            else r["draft"]
        )
        if r["assistant"]:
            draft = "Separate assistant"
        lines.append(
            f'<tr><td><a href="{link}">{escape(r["repo"])}</a></td><td>{escape(r["precision"])}</td><td>{vision}</td><td>{evidence}</td><td>{escape(draft)}</td><td>{r["pinned_tensors"] or "—"}</td></tr>'
        )
    return "\n".join([*lines, "</tbody></table>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--json", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--write-page", action="store_true")
    args = parser.parse_args()
    sources = load_unique_json(REGISTRY / "vision_sources.json")
    results = list(
        inspect(
            sources["releases"],
            load_unique_json(REGISTRY / "mtp_sources.json"),
            args.fetch,
        )
    )
    counts = summary(results)
    print(json.dumps(counts))
    if args.json:
        args.json.write_text(
            json.dumps({"summary": counts, "results": results}, indent=2) + "\n"
        )
    if args.write_page:
        PAGE.write_text(page(results))
    if args.check and PAGE.read_text() != page(results):
        parser.error("regenerate with --write-page")


if __name__ == "__main__":
    main()
