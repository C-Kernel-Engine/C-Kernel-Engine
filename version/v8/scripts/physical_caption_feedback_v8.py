"""Select caption guidelines from annotated events without calling a model."""

import argparse
import json
from pathlib import Path


def validate(data):
    """Each example is one independent recording with an exhaustive set of claims."""
    rules = data["rules"]
    if not isinstance(rules, dict) or not rules:
        raise ValueError("expected candidate rules")
    for name, rule in rules.items():
        if not name or not all(
            isinstance(rule.get(k), str) and rule[k].strip()
            for k in ("cue", "positive", "negative")
        ):
            raise ValueError("each rule needs a cue and two descriptions")
        if rule["positive"] == rule["negative"]:
            raise ValueError("identical descriptions")
    seen = set()
    for split in ("train", "validation", "test"):
        if not data[split]:
            raise ValueError("empty split")
        for example in data[split]:
            key = example["recording"]
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError("duplicate or empty recording")
            seen.add(key)
            for field in ("cues", "claims", "baseline"):
                items = example[field]
                if not isinstance(items, list) or not all(
                    isinstance(i, str) and i for i in items
                ):
                    raise ValueError("expected lists of labels")
                if field != "cues" and not set(items) <= rules.keys():
                    raise ValueError("unknown claim")


def predict(example, rules, policy):
    """An enabled rule overrides only its own claim on matching recordings."""
    result = set(example["baseline"])
    for name, include in policy.items():
        if rules[name]["cue"] in example["cues"]:
            if include:
                result.add(name)
            else:
                result.discard(name)
    return result


def critique(examples, rules, policy):
    correct = 0
    missing = []
    unsupported = []
    for example in examples:
        proposed = predict(example, rules, policy)
        reference = set(example["claims"])
        correct += len(reference & proposed)
        for claims, log in (
            (reference - proposed, missing),
            (proposed - reference, unsupported),
        ):
            log.extend((example["recording"], claim) for claim in sorted(claims))
    total = 2 * correct + len(missing) + len(unsupported)
    return dict(
        correct=correct,
        missing=missing,
        unsupported=unsupported,
        micro_f1=2 * correct / total if total else 1.0,
    )


def evolve(data):
    validate(data)
    rules = data["rules"]
    policy = {}
    history = []

    def score(split):
        return critique(data[split], rules, policy)

    initial = score("validation")
    while True:
        train = score("train")
        current = score("validation")
        best = current["micro_f1"]
        chosen = None
        # Only training errors propose edits. Use a stable order to break ties.
        for kind in ("missing", "unsupported"):
            for name in sorted({claim for _, claim in train[kind]} - policy.keys()):
                candidate = {**policy, name: kind == "missing"}
                if (
                    critique(data["train"], rules, candidate)["micro_f1"]
                    <= train["micro_f1"]
                ):
                    continue
                result = critique(data["validation"], rules, candidate)
                if result["micro_f1"] > best:
                    best = result["micro_f1"]
                    chosen = (name, kind)
        if chosen is None:
            break
        name, kind = chosen
        policy[name] = kind == "missing"
        history.append(dict(rule=name, reason=kind, validation_f1=best))
    return dict(
        policy=policy,
        history=history,
        validation_before=initial,
        validation_after=score("validation"),
        training_remaining=score("train"),
        test_before=critique(data["test"], rules, {}),
        test_after=score("test"),
    )


def render(rules, policy, cues):
    active = [
        rules[name]
        for name, include in sorted(policy.items())
        if include and rules[name]["cue"] in cues
    ]
    if not active:
        raise ValueError("no supported additions for those cues")
    return {k: " ".join(rule[k] for rule in active) for k in ("positive", "negative")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cue", action="append", default=[])
    args = parser.parse_args()
    data = json.loads(args.dataset.read_text())
    report = evolve(data)
    pair = render(data["rules"], report["policy"], args.cue) if args.cue else None
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "feedback.json").write_text(json.dumps(report, indent=2) + "\n")
    if pair:
        (args.output / "pair.json").write_text(json.dumps(pair, indent=2) + "\n")


if __name__ == "__main__":
    main()
