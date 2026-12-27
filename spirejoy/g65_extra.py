"""A separate 48-batch experiment, with paired outcomes and opt-in offline snapshots."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, STREAM, encode, identity
from g28_eval import contrast
from g53_screen import execute
from g62_schedule import stamp
from g64_schedule import get
from g65_picks import counts
from g65_play import configured
from g65_policy import BASE, PRE, TEST, path
from g65_schedule import schedule
from joyrm.settled30 import evaluate
from v8_collect import digest

KEYS = ("binary", "resume", "explore")
LENGTH = 48


def checkpoint(k):
    return path(k, PRE + LENGTH)


def configure(k, h, s, audit=False):
    return configured(checkpoint(k), h, s, STREAM, "one", "unit", audit=audit)


def meta(k):
    root = BASE / k
    data = json.loads((root / "training.json").read_text())
    seeds = "win" if k == "binary" else "full"
    rows = list(map(json.loads, (root / "train.jsonl").read_text().splitlines()))
    if (
        data["init"] != identity(path(seeds, PRE))
        or data["key"] != k
        or data["history"] != digest(root / "train.jsonl")
        or data["source"] != digest(Path("GRAPH65_EXTRA.md"))
        or data["weights"] != identity(checkpoint(k))
        or data["code"] != digest(Path("g65_regular.py"))
        or data["strength"] != (0.01 if k == "explore" else 0)
        or data["rules"] != digest(Path("joyrm/settled30.py"))
        or len(rows) != LENGTH
        or rows[0]["source"] != data["init"]
        or any(
            t["step"] != i + 1
            or t["reward"] != ("W" if k == "binary" else "(J+W)/2")
            or t["maxerr"] > 5e-4
            for i, t in enumerate(rows)
        )
    ):
        raise ValueError("incomplete or changed arm")
    data["tensors"] = digest(checkpoint(k) / "scratch.pt")
    data["batches"] = len(rows)
    data["sampler"] = digest(Path(__file__))
    data["max_error"] = max(r["maxerr"] for r in rows)
    data["totals"] = {
        f: sum(r[f] for r in rows)
        for f in (
            "steps",
            "sweeps",
            "options",
            "used_drafts",
            "observed_drafts",
            "distinct",
        )
    }
    data["counts"] = sum(
        [Counter(v) for r in rows for v in r["cells"].values()], Counter()
    )
    if (
        data["counts"]["resets"] != 16 * LENGTH
        or data["totals"]["used_drafts"] != data["counts"]["draft"]
        or data["totals"]["options"]
        != data["counts"]["draft_options"] + data["counts"]["combat_options"]
    ):
        raise ValueError("wrong schedule")
    return data


def trial(job):
    key, h, s = job
    c, e = configure(key, h, s)
    g = json.loads(execute(c, e).stdout)
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"]
        or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
    ):
        raise ValueError("invalid restart")
    j = evaluate(g, full=True)
    high = 0
    if g["won"]:
        from pulse_reward import Pulse

        boss = {
            k: b
            for k, b in g["bosses"].items()
            if b["act"] == 3 and b["room"] == "boss"
        }
        if len(boss) != 2 or not all(x["cleared"] for x in boss.values()):
            raise ValueError("missing final")
        p = Pulse(h)
        high = int(p.target({"won": True, "bosses": boss}) >= p.reference["cut"])
    picks = g["picks"]
    return dict(
        hero=h,
        opening=s,
        floor=g["floor"],
        picks=picks,
        won=j["won"],
        high=high,
        complete_j=j["joy"],
        act1=int(j["acts"] >= 1),
        act2=int(j["acts"] >= 2),
        size=len(g["deck"]),
        cap=int("cap" in g),
        skip=sum(o[a][0] == 18 for _, _, o, a, _ in picks),
        **j["axes"],
    )


def file(k):
    return BASE / (k + ".jsonl")


def read(k):
    with file(k).open() as f:
        if json.loads(next(f)) != meta(k):
            raise ValueError("stale results")
        data = list(map(json.loads, f))
    if [(x["opening"], x["hero"]) for x in data] != [
        (s, h) for s in TEST for h in HEROES
    ]:
        raise ValueError("different starts")
    return {h: [r for r in data if r["hero"] == h] for h in HEROES}


def play(k, n):
    if file(k).exists():
        read(k)
        return
    temp = file(k).with_suffix(".partial")
    with ProcessPoolExecutor(n) as pool, temp.open("x") as f:
        print(encode(meta(k)), file=f)
        jobs = [(k, h, s) for s in TEST for h in HEROES]
        for i, (job, r) in enumerate(zip(jobs, pool.map(trial, jobs), strict=True), 1):
            if (r["won"] or r["cap"]) and trial(job) != r:
                raise ValueError("bad replay")
            print(encode(r), file=f, flush=True)
            if not i % 500:
                print(k, i, flush=True)
    temp.replace(file(k))
    read(k)


def main():
    import torch

    from g65_policy import birth
    from g65_validate import CHECK, check, sample

    torch.set_num_threads(1)
    d = {k: read(k) for k in KEYS}
    plan = stamp(schedule(get())[PRE : PRE + LENGTH])
    out = {"meta": {}, "validation": {}, "files": {}}
    for k in KEYS:
        a = out["meta"][k] = meta(k)
        if a["plan"] != plan:
            raise ValueError("schedule drift")
        out["files"][k] = digest(file(k))
        net = birth("full")
        net.load_state_dict(torch.load(checkpoint(k) / "scratch.pt", weights_only=True))
        groups = {"draft": [], "combat": [], "other": []}
        for h in HEROES:
            for s in CHECK:
                for tag, r in sample(k, h, s, configure):
                    groups[tag].append(r)
        out["validation"][k] = {t: check(net.eval(), rs) for t, rs in groups.items()}
    vocab = load_vocab()
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    fields = (
        "won",
        "high",
        "act1",
        "act2",
        "skip",
        "floor",
        "complete_j",
        "burst",
        "chain",
        "flow",
        "reuse",
        "size",
        "cap",
    )
    for h in HEROES:
        result = out[h] = {"panel": list(ref[h]), "counts": {}, "sums": {}}
        for k in KEYS:
            result["sums"][k] = {f: sum(x[f] for x in d[k][h]) for f in fields}
            result["counts"][k] = (
                counts(d[k][h], list(ref[h]), vocab).sum(0).astype(int).tolist()
            )
            print(k, h, result["sums"][k], flush=True)
        result["paired"] = {
            "explore-" + k: contrast(d["explore"][h], d[k][h], fields) for k in KEYS[:2]
        }
    Path("results/graph65-extra.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        main()
    else:
        for k in sys.argv[2:]:
            play(k, int(sys.argv[1]))
