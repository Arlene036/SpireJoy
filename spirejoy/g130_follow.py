"""Same early reward, two continuation policies. Report only, after training."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

import g129_bank as bank
import g130_play as play
from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g122_salt import BIN
from joyrm.post127 import evaluate
from v8_collect import digest

ROOT = play.BASE / "follow"
POLICIES = ("parent", "dense")
REPS = 4
COUNT = 10


def source():
    return {
        "policies": {k: play.stamp(k) for k in POLICIES},
        "files": {
            str(p): digest(Path(p))
            for p in (
                "GRAPH130_FOLLOWUP.md",
                "g130_follow.py",
                "g129_bank.py",
                "g122_salt.py",
                "joyrm/post127.py",
                "joyrm/settled30.py",
                "g65_panel.py",
                BIN,
                bank.mark("hold"),
            )
        },
    }


def jobs():
    groups = defaultdict(list)
    for row in bank.records("hold"):
        if row["tag"] == "draft":
            h, s = row["hero"], row["opening"]
            groups[h, bank.schedule(s)[0]].append(
                (h, s, row["index"], row["n_classes"], row["a"])
            )
    rng = Random(130002)
    return [
        job
        for h in HEROES
        for i in (1, 3, 5, 7)
        for job in rng.sample(groups[h, i], COUNT)
    ]


def rollout(actor, h, s, cut=None, rep=None):
    cmd, env = play.settings(actor, h, s, False)
    env.update(SPIRE_TRAIL54="1", SPIRE_STREAM="129010000")
    if cut is not None:
        cmd[0] = BIN
        key = 130720000 + rep
        env.update(
            SPIRE_PREFIX62=encode(cut),
            SPIRE_STREAM=str(key),
            SPIRE_SAMPLE122=str(key * 1000000007 + s),
        )
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"] != len(cut or [])
        or g["end"] != len(g["trace54"])
        or g["trace54"][: len(cut or [])] != (cut or [])
    ):
        raise ValueError("unmatched replay")
    return g


def sample(job):
    h, s, j, n, a = job
    base = rollout("parent", h, s)
    _tag, t, idx, act = next(x for x in bank.locate(base, s) if x[0] == "draft")
    if t != j or base["trace54"][j] != [10, a, n]:
        raise ValueError("wrong draft state")
    prefix = base["trace54"][:j]
    expected = next(p[:3] for p in base["picks"] if p[4] == j)
    for actor in POLICIES:
        check = rollout(actor, h, s, prefix, 0)
        if next((p[:3] for p in check["picks"] if p[4] == j), None) != expected:
            raise ValueError("different legal menu")
    result = []
    censored = 0
    for actor in POLICIES:
        series = []
        for rep in range(REPS):
            scores = []
            for k in range(n):
                cut = [*prefix, [10, k, n]]
                g = rollout(actor, h, s, cut, rep)
                if any(
                    g["bosses"][str(b)] != base["bosses"][str(b)] for b in range(idx)
                ):
                    raise ValueError("different prior battles")
                if "cap" in g:
                    censored += 1
                v = evaluate(g["bosses"], idx, g["won"], act)
                scores.append(v)
            series.append(scores)
        result.append(series)
    return {"job": job, "censored": censored, "rows": result}


def one(job):
    path = ROOT / f"{job[0]}-{job[1]}.json"
    if not path.exists():
        doc = sample(job)
        path.with_suffix(".tmp").write_text(encode(doc))
        path.with_suffix(".tmp").replace(path)
    result = json.loads(path.read_text())
    if tuple(result["job"]) != job:
        raise ValueError("entry changed")
    return result, digest(path)


def best(x):
    m = np.abs(np.max(x, axis=-1, keepdims=True) - x) < 1e-8
    return m / m.sum(axis=-1, keepdims=True)


def crossover(q):
    x = np.asarray(q, dtype=float)
    if (
        x.ndim != 3
        or x.shape[:2] != (2, 4)
        or x.shape[2] < 2
        or not np.isfinite(x).all()
    ):
        raise ValueError("bad trial design")
    halves = x.reshape(2, 2, 2, -1).mean(2)
    p = best(halves)
    # Select on one half, compare selectors on the opposite half of the same actor.
    held = halves[:, ::-1, :]
    credit = ((p - p[::-1]) * held).sum(-1).mean(1)
    apparent = best(x.mean(1))
    return {
        "continuation_gain": float(x[1].mean() - x[0].mean()),
        "different_top": float(1 - apparent[0] @ apparent[1]),
        "switch_policy_half": float(1 - (p[0] * p[1]).sum(-1).mean()),
        "switch_seed_half": float(1 - (p[:, 0] * p[:, 1]).sum(-1).mean()),
        "parent_match": float(credit[0]),
        "dense_match": float(credit[1]),
        "pooled_match": float(credit.mean()),
    }


def estimates(rows):
    if not rows:
        raise ValueError("no valid menus")
    return {k: paired([r[k] for r in rows]) for k in rows[0]}


def main(n):
    ROOT.mkdir(exist_ok=True, parents=True)
    origin = ROOT / "source.json"
    start = source()
    if origin.exists() and json.loads(origin.read_text()) != start:
        raise ValueError("changed settings")
    origin.write_text(encode(start))
    out = {"source": start, "hashes": []}
    rows = defaultdict(list)
    with ProcessPoolExecutor(n) as pool:
        for item, sha in pool.map(one, jobs()):
            out["hashes"].append(sha)
            rows[item["job"][0]].append(item)
            if len(out["hashes"]) % 8 == 0:
                print(len(out["hashes"]), flush=True)
    for h, group in rows.items():
        valid = [r for r in group if r["censored"] == 0]
        y = [np.array(r["rows"]) for r in valid]
        stats = {
            "assigned": len(group),
            "valid": len(y),
            "options": sum(t.shape[2] for t in y),
            "runs": sum(int(np.prod(t.shape[:3])) for t in y),
            "wins": int(sum(t[..., 6].sum() for t in y)),
        }
        for k, c in (("value", 3), ("progress", 0)):
            stats[k] = estimates(
                [crossover(t[..., c : c + 3] @ np.array([0.3, 0.4, 0.3])) for t in y]
            )
        out[h] = stats
    if start != source():
        raise ValueError("inputs changed")
    Path("results/graph130-follow.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
