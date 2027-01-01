"""Trace both saved controls to their shared random initialization and count actual updates."""

import json
from pathlib import Path

from g26_eval import encode, identity
from g124_play import ARMS, folder
from v8_collect import digest

OUT = Path("results/graph124-lineage.json")


def stage(rows):
    if len(rows) != 64 or len({r["reward"] for r in rows}) != 1:
        raise ValueError("unexpected training phase")
    return {
        "reward": rows[0]["reward"],
        "batches": len(rows),
        "primary_steps": sum(r["steps"] for r in rows),
        "batches_with_steps": sum(r["steps"] > 0 for r in rows),
        "search_distillation_steps": sum(
            len(r.get("transfer", {}).get("loss", [])) for r in rows
        ),
        "order_steps": sum(len(r.get("orders", {}).get("loss", [])) for r in rows),
        "draft_replays": sum(len(r.get("replay", {}).get("ce", [])) for r in rows),
        "swept_menus": sum(r["sweeps"] for r in rows),
        "distinct_targets": sum(r["distinct"] for r in rows),
    }


def report():
    initial = Path("results/graph103-origin.json")
    reference = json.loads(initial.read_text())["start"]
    doc = {"code": digest(Path(__file__)), "init_audit": digest(initial)}
    for k in ("practice", "binary"):
        root = folder(ARMS[k]).parent
        data = root / "train.jsonl"
        meta = root / "complete.json"
        record = json.loads(meta.read_text())
        runs = list(map(json.loads, data.read_text().splitlines()))
        if record["log"] != digest(data) or [r["step"] for r in runs] != list(
            range(1, 129)
        ):
            raise ValueError("missing batch")
        warm = Path("runs/g86") / ("pre_w" if k == "binary" else "pre_j")
        if record["warm"] != digest(warm / "complete.json") or runs[:64] != list(
            map(json.loads, (warm / "train.jsonl").read_text().splitlines())
        ):
            raise ValueError("unverified pretraining")
        for i in (0, 64, 128):
            weights = identity(root / f"step{i}")
            if (
                weights != record["weights"][str(i)]
                or (i < 128 and weights != runs[i]["source"])
                or (i == 0 and weights != reference)
            ):
                raise ValueError(("checkpoint mismatch", k, i))
        doc[k] = {
            "metadata": digest(meta),
            "log": digest(data),
            "warm": record["warm"],
            "start": reference,
            "final": record["weights"]["128"],
            "plan": record["plan"],
            "sampler": record["runner"],
            "early": stage(runs[:64]),
            "later": stage(runs[64:]),
        }
    return doc


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
