"""One new menu per opening. Same continuation for every probability vector."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import FIELDS, pay
from g55_bank import offset as boundary
from g56_policy import offset
from g57_context import soft
from g65_panel import paired
from g68_play import BASE, settings, stamp
from v8_collect import digest
from v9_data import decode

START = 176400000
COUNT = 160
REPS = 3
ROOT = BASE / "panel"
PAIRS = (
    ("full", "flat"),
    ("full", "neural"),
    ("full", "only_search"),
    ("neural", "uniform"),
)


def observe(key, h, s, file, cut=None):
    cmd, env = settings(key, h, s, False)
    env["SPIRE_TRAIL54"] = "1"
    cmd[5:7] = ["trace-cal", file]
    if cut is not None:
        env["SPIRE_PREFIX62"] = encode(cut)
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["practice"]
        or g["retry"]
        or (
            cut is not None
            and (g["trace54"][: len(cut)] != cut or g["restart62"] != len(cut))
        )
    ):
        raise ValueError("mismatched prefix")
    return g


def extract(p, g, j):
    row = next(r for r in decode(p) if r["index"] == j)
    probe = next(v for v in g["probes51"] if v[0] == j)
    return row, probe, offset(probe[5])


def collect(job, source="full", control="flat"):
    h, s = job
    with TemporaryDirectory() as d:
        p = Path(d) / "bin"
        g = observe(source, h, s, p)
        candidates = [v for v in g["probes51"] if v[3] in (1, 2) and v[2] <= 3]
        if not candidates:
            return None
        # Scatter early-turn tests throughout the run without selecting the
        # most interesting failures, conflicting options or specific cards.
        j = candidates[int(np.random.default_rng(s + 68).integers(len(candidates)))][0]
        cut = g["trace54"][:j]
        first, probe, a = extract(p, g, j)
        n = first["n_classes"]
        fight = boundary(g, j, True)
        other = observe(control, h, s, p, cut)
        second, check, b = extract(p, other, j)
        if probe[:5] != check[:5] or boundary(other, j, True) != fight:
            raise ValueError("different question")
        for field in ("cat", "cls_kind", "cls_tok"):
            np.testing.assert_array_equal(first[field], second[field])
        raw = first["logits"] - a
        np.testing.assert_allclose(raw, second["logits"] - b, rtol=0, atol=4e-6)
        cmd, env = settings(source, h, s, False)
        cmd[5:7] = ["sweep", p, str(j)]
        env.update(
            SPIRE_FORK53="1,2",
            SPIRE_REPS53=str(REPS + 1),
            SPIRE_TRAIL54="1",
        )
        ref, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        if (
            ref["trace54"][:j] != cut
            or ref["restart62"] != 0
            or next(x for x in ref["probes51"] if x[0] == j) != probe
            or [r["fork"] for r in arms]
            != [[j, probe[4], u, i, n] for u in range(REPS + 1) for i in range(n)]
            or any(
                ref[k] != arms[first["a"]][k] or ref[k] != g[k]
                for k in ("won", "floor", "deck", "bosses")
            )
            or any(
                r["practice"] or r["retry"] or ("cap" in r and r["cap"][0] != "turns")
                for r in arms
            )
        ):
            raise ValueError("failed factual validation")
        # Exclude the replay stream that selected this menu.
        samples = np.asarray([pay(x, fight) for x in arms[n:]]).reshape(
            REPS, n, len(FIELDS)
        )
        q = samples.mean(0)
        return {
            "index": j,
            "turn": probe[2],
            "fight": fight,
            "seed": s,
            "raw": raw.tolist(),
            "a": a.tolist(),
            "b": b.tolist(),
            "q": q.tolist(),
            "agreement": crossfit(samples),
            "caps": sum("cap" in r for r in arms[n:]),
        }


def crossfit(samples):
    """Choose by two streams, measure the advantage on a third, rotate.

    Ties split mass. Count a flat training fold as uniform, including when
    all options have zero wins. Simulation estimates only, no learner inputs.
    """
    n = len(samples)
    if n != 3 or samples.shape[-1] != len(FIELDS):
        raise ValueError("expected three independent continuation streams")
    result = {}
    for name, fields in {
        "win": ["win"],
        "joint": ["win", "joy"],
        "joy": ["joy"],
        "fight": ["clear1"],
        "three": ["clear3"],
    }.items():
        values = samples[:, :, [FIELDS.index(k) for k in fields]].mean(-1)
        contrasts = []
        for j in range(n):
            fit = np.delete(values, j, axis=0).mean(0)
            best = fit >= fit.max() - 1e-9
            diff = best / best.sum() - 1 / len(best)
            contrasts.append(
                [
                    float(not best.all()),
                    float(diff @ fit),
                    float(diff @ values[j]),
                    *(diff @ samples[j]),
                ]
            )
        keys = ("informative", "fitted", "held", *FIELDS)
        result[name] = dict(zip(keys, np.mean(contrasts, axis=0).tolist(), strict=True))
    return result


def compare(row):
    raw, a, b, q = (np.asarray(row[k]) for k in ("raw", "a", "b", "q"))
    z = {
        "full": raw + a,
        "flat": raw + b,
        "neural": raw,
        "only_search": a,
        "uniform": raw * 0,
    }
    ps = {k: soft(v) for k, v in z.items()}
    out = {}
    for left, right in PAIRS:
        x, y = ps[left], ps[right]
        delta = x - y
        out[left + "-" + right] = {
            "flip": float(x.argmax() != y.argmax()),
            "tv": float(np.abs(delta).sum() / 2),
            **{k: float(v) for k, v in zip(FIELDS, delta @ q, strict=True)},
        }
    return out


def table(data):
    items = [r for r in data if r]
    if not items:
        raise ValueError("no matched state")
    metrics = [compare(r) for r in items]
    return {
        "n": len(items),
        "missing": len(data) - len(items),
        "caps": sum(r["caps"] for r in items),
        "actions": sum(len(r["q"]) for r in items),
        "agreement": {
            key: {k: paired([r["agreement"][key][k] for r in items]) for k in vals}
            for key, vals in items[0]["agreement"].items()
        },
        "comparisons": {
            k: {m: paired([r[k][m] for r in metrics]) for m in v}
            for k, v in metrics[0].items()
        },
    }


def worker(job):
    h, s = job
    path = ROOT / f"{h}-{s}.json"
    if not path.exists():
        temp = path.with_suffix(".partial")
        temp.write_text(encode(collect(job)))
        temp.replace(path)
    return json.loads(path.read_text())


def main(n):
    ROOT.mkdir(exist_ok=True, parents=True)
    identity = {
        "code": digest(Path(__file__)),
        "actors": {k: stamp(k) for k in ("full", "flat")},
        "start": START,
        "count": COUNT,
        "reps": REPS,
    }
    meta = ROOT / "manifest"
    if meta.exists() and meta.read_text() != encode(identity):
        raise ValueError("changed panel")
    meta.write_text(encode(identity))
    out = {"source": identity}
    with ProcessPoolExecutor(n) as pool:
        for h in HEROES:
            rows = list(pool.map(worker, [(h, s) for s in range(START, START + COUNT)]))
            out[h] = table(rows)
            print(h, out[h]["n"], flush=True)
    Path("results/graph68-panel.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
