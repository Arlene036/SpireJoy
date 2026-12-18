"""Audit unspent and generated resources independently of the policy and RM."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from joy16_replay import ROOT, strip, traces
from joy16_rewards import isolated, load
from joyrm.lineage import transfers
from joyrm.realized import timeline
from junction_data import write
from mesh_loop import inspect
from v9_score import raw


def audit(b):
    events, plays = timeline(b)
    graph = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    providers, callers, counts = transfers(b, graph)
    burns = {a[1] for _, (_, _, _, a) in events if a[0] == "burn"}
    lo, n = b["original"]
    original = range(lo, lo + n)
    out = Counter(
        battles=1, burned=len(burns), burned_original=sum(u in original for u in burns)
    )
    out.update({"caller_" + k: v for k, v in counts.items()})
    loop = inspect(b)
    out.update(
        pool8=bool(loop["at_eight"]),
        cycle=bool(loop["cycle"]),
        sustained=bool(loop["sustained"]),
    )
    # Non-learned, intentionally crude burn count to test as a negative control.
    if len(burns) >= 8:
        out.update(
            many=1, many_small=bool(loop["at_eight"]), many_cycles=bool(loop["cycle"])
        )
    direct = set()
    for j, i, value in graph["ledger"]:
        t, _, _, a = events[j][1]
        if (
            i in plays
            and plays[i].turn == t
            and value > 0
            and a[0] == "hit"
            and a[5][0] == "self"
        ):
            direct.add(i)
    seen = {}
    for i, p in plays.items():
        reached = {i}
        for typ, key in providers[i]:
            if typ == "play" and key in seen and plays[key].turn == p.turn:
                reached.update(seen[key])
        seen[i] = reached
    productive = set().union(*(seen[i] for i in direct))
    out["generated_direct_turns"] = len(
        {plays[i].turn for i in direct if plays[i].generated}
    )
    for i, p in plays.items():
        if not p.auto or p.source is None:
            continue
        out["auto"] += 1
        for j, _ in p.events["gain"]:
            out["nested_gains"] += 1
            origin = callers[j][0]
            out[f"nested_{origin}_gains"] += 1
            if origin == "play" and i in productive:
                out["refunder_on_direct_path"] += 1
    return out


def main():
    labels = load()
    compare = json.loads(Path("runs/mesh/loop.json").read_text())
    sample = None
    counts = defaultdict(Counter)
    for split, key, i, _, g in traces():
        if not g["won"]:
            continue
        h = key.split("-")[0]
        for b in g["bosses"].values():
            counts[h].update(audit(b))
        if strip(g) == compare:
            sample = g
            stamp = labels[split][key][i]
    if not sample:
        raise ValueError("reference loop unavailable")
    (r,) = isolated([sample])
    if stamp != r["reward"] or not any(
        inspect(b)["cycle"] for b in sample["bosses"].values()
    ):
        raise ValueError("unverified reference loop")
    write(ROOT / "loop.json", sample)
    write(ROOT / "loop-receipt.json", r)
    write(ROOT / "origins.json", counts)
    print(counts, flush=True)


if __name__ == "__main__":
    main()
