"""Validate local blind exports against the matching bank. No automatic policy update."""

import json
from collections import defaultdict
from pathlib import Path

from v2_env import ROOT, load


def import_ratings(paths, bank="blend", phase="dev", reader=None):
    mapping = json.loads((ROOT / f"{bank}-bank.json").read_text())
    feedback = {}
    for path in sorted(paths, key=lambda p: p.stat().st_mtime):
        obj = json.loads(path.read_text())
        if obj.get("version") != "spirejoy-v2-" + bank:
            continue
        for k in set(obj["ratings"]) | set(obj["notes"]):
            if k not in mapping:
                raise ValueError("Unknown case")
            row = feedback.setdefault(k, {"choices": {}})
            if k in obj["ratings"]:
                y = obj["ratings"][k]
                if y is not None and not (type(y) is int and 0 <= y <= 5):
                    raise ValueError("Invalid rating")
                row["score"] = y
            if k in obj["notes"]:
                row["note"] = obj["notes"][k]
        for where, choice in obj.get("choices", {}).items():
            k, item = where.split("-")
            c, model, s = mapping[k]
            d = (
                reader(c, model, s)
                if reader
                else load(ROOT / f"{phase}_{model}/{c}-{s}.gz")
            )
            picks = [j for j, p in enumerate(d["path"]) if p["type"] == 10]
            if not item.isdecimal() or int(item) >= len(picks):
                raise ValueError("Invalid decision")
            j = picks[int(item)]
            p = d["path"][j]
            if type(choice) is not int or not 0 <= choice < len(p["actions"]):
                raise ValueError("Invalid choice")
            feedback.setdefault(k, {"choices": {}})["choices"][j] = [
                p["selected"],
                choice,
            ]
    counts = defaultdict(
        lambda: {
            "shown": 0,
            "scored": 0,
            "joy": 0,
            "unknown": 0,
            "local": 0,
            "agree": 0,
        }
    )
    for k, (c, model, s) in mapping.items():
        group = counts[c + "/" + model]
        group["shown"] += 1
        row = feedback.get(k, {})
        score = row.get("score")
        group["scored"] += score is not None
        group["joy"] += score is not None and score >= 3
        group["unknown"] += score is None
        for selected, choice in row.get("choices", {}).values():
            group["local"] += 1
            group["agree"] += selected == choice
    return {"counts": dict(counts), "feedback": feedback}


if __name__ == "__main__":
    import sys

    export = import_ratings(
        [Path(p) for p in sys.argv[1:]]
        if sys.argv[1:]
        else (Path.home() / "Downloads").glob("spirejoy-v2-blend*.json")
    )
    if export["feedback"]:
        (ROOT / "responses.json").write_text(
            json.dumps(export, ensure_ascii=False, indent=2)
        )
    print(json.dumps(export["counts"], indent=2))
