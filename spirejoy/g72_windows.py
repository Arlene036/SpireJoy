"""Summaries of post-action window coverage. Player behavior never enters this study."""

import json
from collections import Counter
from pathlib import Path

from g26_eval import HEROES, encode
from g71_windows import aggregate, measure
from g72_play import BASE, KEYS, PRE, STEPS
from g72_schedule import schedule
from v8_collect import digest


def extract(name, plan):
    path = BASE / name / "train.jsonl"
    batches = list(map(json.loads, path.read_text().splitlines()))
    results = []
    for i, b in zip(range(PRE, STEPS), batches, strict=True):
        expected = {(h, s): (k, p) for h, s, k, p, t in plan[i] if t == "10"}
        stats = Counter()
        for r in b["outcomes"]:
            h, s = r["hero"], r["opening"]
            k, p = expected.pop((h, s))
            if k != r["phase"] or (p and (r["at"] != len(p) or r["act"] != 2)):
                raise ValueError("unexpected prefix")
            row = measure(r, "win" if name == "win" else "terminal")
            if name == "bridge":
                scores = [a[0] / 4 + a[1] / 2 + a[2] / 8 for a in r["values"]]
                row["mean_return_spread"] = max(scores) - min(scores)
                row["different_return"] = int(row["mean_return_spread"] > 1e-8)
            del row["changed_winner"]
            results.append((h, k, row))
            stats.update(row)
        if (
            stats["options"]
            != sum(v.get("draft_options", 0) for v in b["cells"].values())
            or stats["different_w"] != b["credit"].get("draft_win_varies", 0)
            or b["objective"] != name
            or any(k == "second" for k, p in expected.values())
        ):
            raise ValueError("unverified coverage")
    return {
        "history": digest(path),
        "total": aggregate([x for _, _, x in results]),
        "parts": {
            h + "/" + k: aggregate([x for hh, kk, x in results if (hh, kk) == (h, k)])
            for h in HEROES
            for k in ("second", "new")
        },
    }


def main():
    plan = schedule()
    output = {k: extract(k, plan) for k in KEYS}

    def menus(k):
        return json.loads((BASE / k / "train.jsonl").read_text().splitlines()[0])[
            "outcomes"
        ]

    if any(
        menus(k) != menus("full") for k in ("gate", "rank", "spread", "free", "bridge")
    ):
        raise ValueError("mismatched initial batch")
    Path("results/graph72-windows.json").write_text(encode(output) + "\n")


if __name__ == "__main__":
    main()
