"""Capture blindfolded alternatives at each public combat decision."""

import json
import subprocess
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g49_bank import actor, summary
from g50_bank import digest_bytes
from g50_play import model
from g51_runner import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

ROOT = Path("runs/g51")
SPLIT = {"train": (142100000, 512), "panel": (142200000, 96)}
TEST = [s + i for s in (142300000, 142500000, 142700000, 142900000) for i in range(250)]
CFG = (3, 4, 20, 110, 160, 150, 3, 1)


def setup(h, s, mode, dst, config, verify=False):
    cmd, env = actor(h, s, mode, dst, BIN)
    env["SPIRE_BLIND51"] = ",".join(map(str, config))
    if verify:
        env["SPIRE_CHECK51"] = "1"
    return cmd, env


def stamp():
    return {
        "runner": digest(BIN),
        "cfg": list(CFG),
        "model": model("ref50"),
        "files": {
            p: digest(Path(p))
            for p in (
                "g51_bank.py",
                "g51_runner.py",
                "GRAPH51_PLAN.md",
                "g50_search.py",
                "g49_runner.py",
                "joyrm/settled30.py",
            )
        },
    }


def tasks(k):
    start, n = SPLIT[k]
    return [(k, h, s) for s in range(start, start + n) for h in HEROES]


def path(t):
    k, h, s = t
    return ROOT / k / f"{h}-{s}.json"


def validate(r, p):
    i, _f, _t, kind, _act, worlds, c, a = p
    m = r["n_classes"]
    q = np.asarray(worlds)
    if (
        r["index"] != i
        or kind != r["dtype"]
        or not r["is_combat"]
        or a != r["a"]
        or not 0 <= c < m
        or q.shape != (CFG[0], m)
        or not np.isfinite(q).all()
    ):
        raise ValueError("wrong action or missing alternative")
    z = r["logits"].astype(float)
    margin = z - z.max()
    scores = (
        q.mean(0) + CFG[6] * np.clip(margin, -8, 0) + 0.001 * np.clip(margin, -100, 0)
    )
    if scores.max() - scores[a] > 1e-4:
        raise ValueError("score mismatch")
    return q


def collect(t):
    k, h, s = t
    p = path(t)
    z = p.with_suffix(".z")
    if p.exists():
        d = json.loads(p.read_text())
        if d["digest"] != digest(z) or (h, s) != (d["hero"], d["opening"]):
            raise ValueError("stale cache")
        return h, d["counts"]
    verify = k == "panel"
    with TemporaryDirectory(dir=p.parent) as temp:
        trace = Path(temp) / "trace"
        cmd, env = setup(h, s, "trace-cal", trace, CFG, verify)
        g = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
        if "cap" in g:
            raise ValueError("censored teacher")
        if verify:
            cmd, env = setup(h, s, "cal", "-", CFG)
            other = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
            if (
                digest_bytes(other) != digest_bytes(g)
                or other["probes51"] != g["probes51"]
            ):
                raise ValueError("trace mismatch")
        rows = list(decode(trace))
        probes = g["probes51"]
        if len(rows) != g["end"] or [
            r["index"] for r in rows if r["is_combat"] and r["n_classes"] > 1
        ] != [p[0] for p in probes]:
            raise ValueError("incomplete coverage")
        v = evaluate(g, full=True)
        totals = Counter(
            n=1,
            act1=int(v["acts"] >= 1),
            act2=int(v["acts"] >= 2),
            won=int(g["won"]),
            joy=v["joy"],
            floor=g["floor"],
        )
        for x in probes:
            i, _, _, kind, act, _, c, a = x
            r = rows[i]
            q = validate(r, x)
            choices = r["cls_kind"]
            totals.update(
                menus=1,
                options=len(choices),
                changed=int(a != c),
                choice=int(kind != 1),
                choice_changed=int(kind != 1 and a != c),
                later=int(act > 1),
                invariant=int(verify),
                pot_parent=int(choices[c] in (4, 5)),
                pot_played=int(choices[a] in (4, 5)),
                pot_available=int(np.isin(choices, [4, 5]).any()),
                beyond_bound=int(float(r["logits"].max() - r["logits"][a]) > 4.0),
                unanimous=int((q[:, a] > q[:, c]).all()),
            )
        z.write_bytes(zlib.compress(trace.read_bytes(), 1))
        out = {
            "hero": h,
            "opening": s,
            "digest": digest(z),
            "log": digest_bytes(g),
            "summary": summary(g),
            "counts": totals,
            "probes": probes,
        }
        tmp = Path(temp) / "r"
        tmp.write_text(encode(out))
        tmp.replace(p)
        return h, totals


def run(k, n):
    d = ROOT / k
    d.mkdir(parents=True, exist_ok=True)
    src = stamp()
    p = d / "origin.json"
    if p.exists() and json.loads(p.read_text()) != src:
        raise ValueError("different simulation")
    p.write_text(encode(src))
    stats = {h: Counter() for h in HEROES}
    with ProcessPoolExecutor(n) as pool:
        for i, (h, v) in enumerate(pool.map(collect, tasks(k)), 1):
            stats[h].update(v)
            if i % 128 == 0:
                print(k, i, stats, flush=True)
    if stamp() != src:
        raise ValueError("changed source")
    (d / "complete.json").write_text(
        encode({path(t).name: digest(path(t)) for t in tasks(k)})
    )
    (d / "totals.json").write_text(encode(stats))


if __name__ == "__main__":
    for k in sys.argv[2:]:
        run(k, int(sys.argv[1]))
