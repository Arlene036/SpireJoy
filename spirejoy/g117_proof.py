"""Check training provenance and match every paired seed, budget and starting point."""

import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import fmean

from g26_eval import encode, identity
from g106_train import REPLAY
from g117_encounters import BASE, TEST, records
from g117_train import PARENT, SCALE, jobs, origins, plan, training_digest
from v8_collect import digest

RESULT = Path("results/graph117-training.json")


def validate():
    sources = origins()
    bank = training_digest()
    schedule = plan()
    out = {}
    parent = identity(PARENT)
    exclude = set(TEST) | {s["opening"] for s in records("hold")}
    template = None
    for k, scale in SCALE.items():
        root = BASE / k
        data = json.loads((root / "complete.json").read_text())
        logs = root / "train.jsonl"
        batches = list(map(json.loads, logs.read_text().splitlines()))
        if (
            data["source"] != sources
            or data["name"] != k
            or data["scale"] != scale
            or data["trials"] != bank
            or data["tensor"] != digest(root / "step200/scratch.pt")
            or data["weights"] != identity(root / "step200")
            or data["log"] != digest(logs)
            or not 0 <= data["teacher_error"] < 5e-4
            or len(batches) != 24
            or batches[0]["source"] != parent
            or any(data["weights"][p] == parent[p] for p in ("combat", "build"))
        ):
            raise ValueError("changed training inputs or network")
        pairs = []
        totals = Counter()
        starts = Counter()
        for i, row in enumerate(batches, 104):
            t = row["transfer"]
            if (
                not row["steps"]
                or not 0 <= row["maxerr"] < 5e-4
                or row["step"] != i + 73
                or row["rule"] != "(W+.90K+.10J)/2"
                or t["updates"] != REPLAY
                or len(t["conditional"]) != 48
                or t["copies"]["mismatch"]
                or not all(map(isfinite, t["matched"].values()))
                or not any(t["shared_delta"].values())
                or row["sweeps"] + row["fixed_forks"]
                != sum(v["menus"] for v in row["all_forks"].values())
            ):
                raise ValueError("missing or invalid updates")
            for x, job in zip(row["paired"], jobs(root, schedule, i), strict=True):
                _, h, s, stream, cut, _, kind, mode, _ = job
                if x != [h, s, stream, kind, len(cut), mode == "raw"] or s in exclude:
                    raise ValueError("unpaired simulation")
                starts[h + ("/resumed" if cut else "/fresh")] += 1
                pairs.append(x)
            for group in row["all_forks"].values():
                totals.update(group)
        if template is not None and template != (pairs, data["groups"]):
            raise ValueError("different budgets")
        template = (pairs, data["groups"])
        seq = [row["transfer"]["matched"] for row in batches]
        data.update(
            starts=starts,
            branches=totals,
            rule=batches[0]["rule"],
            updates=len(batches),
            maxerr=max(r["maxerr"] for r in batches),
            ppo=sum(r["steps"] for r in batches),
            offline=REPLAY * len(batches),
            online=48 * len(batches),
            excluded=sum(r["fixed_forks"] for r in batches),
            matched={
                tag: {key: fmean(v[key] for v in vals) for key in seq[0]}
                for tag, vals in [
                    ("first", seq[:4]),
                    ("average", seq),
                    ("last", seq[-4:]),
                ]
            },
        )
        out[k] = data
    if any(
        out["imitate"]["weights"][p] == out["rescue"]["weights"][p]
        for p in ("build", "combat")
    ):
        raise ValueError("no training intervention")
    return {
        "training": out,
        "parent": parent,
        "lineage": digest(Path("results/graph116-training.json")),
        "audit": digest(Path(__file__)),
    }


if __name__ == "__main__":
    result = validate()
    RESULT.write_text(encode(result) + "\n")
    for k, r in result["training"].items():
        print(k, r["starts"], r["branches"], r["matched"]["average"])
