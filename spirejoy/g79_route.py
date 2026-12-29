"""Intervene on one decision under fixed stage-one continuations on unseen starts."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g79_play import BASE, settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

ROOT = BASE / "route"
OPENINGS = range(198400000, 198400128)
TYPES = {"map": 9, "rest": 15}


def scored(g):
    r = evaluate(g, full=True)
    return [int(r["acts"] >= 1), r["joy"]]


def collect(job):
    h, s, lock = job
    path = ROOT / f"{h}-{s}.json"
    if path.exists():
        r = json.loads(path.read_text())
        if r["lock"] != lock or (r["hero"], r["opening"]) != (h, s):
            raise ValueError("bad source")
        return r
    c, e = settings("base", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"]:
        raise ValueError("bad start")
    r = {"hero": h, "opening": s, "lock": lock}
    end = next((j for j, act, *_ in g["gates54"] if act > 1), len(g["trace54"]))
    for k, t in TYPES.items():
        menus = [
            (j, a, n)
            for j, (kind, a, n) in enumerate(g["trace54"][:end])
            if kind == t and n > 1
        ]
        r[k] = {"status": "missing"}
        if not menus:
            continue
        j, a, n = menus[(s - OPENINGS.start) % len(menus)]
        with TemporaryDirectory(dir=ROOT) as tmp:
            p = Path(tmp) / "snapshot"
            cmd = c.copy()
            cmd[5:7] = ["sweep", p, str(j)]
            env = dict(e, SPIRE_FORK53=str(t), SPIRE_REPS53="3")
            factual, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
            snap = next(x for x in decode(p) if x["index"] == j)
        if (
            snap["dtype"] != t
            or snap["a"] != a
            or snap["n_classes"] != n
            or factual["trace54"] != g["trace54"]
            or any(arms[a][key] != g[key] for key in ("bosses", "won", "floor", "deck"))
            or any(x["practice"] or x["retry"] for x in arms)
            or [v["fork"] for v in arms]
            != [[j, 1, u, i, n] for u in range(3) for i in range(n)]
        ):
            raise ValueError(("wrong menu or replay", h, s, j, t, arms[0]["fork"]))
        if any("cap" in v for v in arms):
            r[k] = {"status": "cap"}
            continue
        f = ROOT / f"{h}-{s}-{k}.npz"
        # The opening stream selected the state. Use only the two new paired streams.
        np.savez_compressed(f, **snap)
        r[k] = {
            "status": "ok",
            "snapshot": digest(f),
            "scores": snap["logits"].tolist(),
            "q": np.array([scored(x) for x in arms[n:]])
            .reshape(2, n, 2)
            .mean(0)
            .tolist(),
        }
    path.write_text(encode(r))
    return r


def summarize(p, q):
    keys = list(p)
    out = {}
    for a, b in (
        ("full", "strict"),
        ("full", "base"),
        ("strict", "base"),
        ("strict", "win"),
    ):
        change = [x - y for x, y in zip(p[a], p[b], strict=True)]
        effects = np.array([d @ v for d, v in zip(change, q, strict=True)])
        out[a + "-" + b] = {
            "tv": paired([np.abs(d).sum() / 2 for d in change]),
            "different_best": sum(
                int(x.argmax() != y.argmax()) for x, y in zip(p[a], p[b], strict=True)
            ),
            "pass1": paired(effects[:, 0]),
            "joy": paired(effects[:, 1]),
        }
    return {
        "differences": out,
        "expected": {
            k: np.mean([x @ v for x, v in zip(p[k], q, strict=True)], axis=0).tolist()
            for k in keys
        },
        "nonconstant": sum(int(np.ptp(v[:, 0]) > 0) for v in q),
    }


def report(data):
    import torch

    from g79_gate import actor, predict

    torch.set_num_threads(1)
    names = ("base", "full", "strict", "win")
    nets = {k: actor(k) for k in names}
    out = {
        "code": digest(Path(__file__)),
        "policies": {k: stamp(k) for k in names},
        "results": {},
    }
    for h in HEROES:
        for k in TYPES:
            counts = Counter()
            rows = []
            q = []
            for r in data:
                if r["hero"] != h:
                    continue
                x = r[k]
                counts.update([x["status"]])
                if x["status"] != "ok":
                    continue
                f = ROOT / f"{h}-{r['opening']}-{k}.npz"
                if digest(f) != x["snapshot"]:
                    raise ValueError("changed menu")
                with np.load(f, allow_pickle=False) as z:
                    row = {key: v.item() if v.ndim == 0 else v for key, v in z.items()}
                rows.append((x, row))
                q.append(np.array(x["q"]))
            probs = {key: predict(n, rows) for key, n in nets.items()}
            for (x, _), p in zip(rows, probs["base"], strict=True):
                if not np.allclose(
                    p, torch.tensor(x["scores"]).softmax(0).numpy(), rtol=0, atol=5e-6
                ):
                    raise ValueError("wrong base")
            out["results"][h + "/" + k] = {"counts": counts, **summarize(probs, q)}
    Path("results/graph79-route.json").write_text(encode(out) + "\n")


def main(n):
    ROOT.mkdir(exist_ok=True)
    lock = {"code": digest(Path(__file__)), "actor": stamp("base")}
    with ThreadPoolExecutor(n) as pool:
        data = list(pool.map(collect, [(h, s, lock) for s in OPENINGS for h in HEROES]))
    if "--report" in sys.argv:
        report(data)


if __name__ == "__main__":
    main(int(sys.argv[1]))
