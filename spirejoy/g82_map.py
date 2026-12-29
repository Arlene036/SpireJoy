"""Unselected route check. Unlike the failure audit, eligibility uses only the prefix."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import FIELDS, offset, pay
from g65_panel import paired
from g71_signal import summary
from g82_panel import cross_score
from g82_play import BASE, TEST, settings, stamp
from v8_collect import digest
from v9_data import decode

ROOT = BASE / "map"
START = 205800000
COUNT = 128
ACTOR = "prior"


def locate(g):
    for j, (kind, _, n) in enumerate(g["trace54"]):
        if kind != 9 or n < 2:
            continue
        act = next(r[1] for r in reversed(g["gates54"]) if r[0] <= j)
        if act != 1:
            break
        if offset(g, j, False) >= 2:
            return j
    return None


def collect(job):
    h, s, src = job
    dest = ROOT / f"{h}-{s}.json"
    if dest.exists():
        row = json.loads(dest.read_text())
        if row["source"] != src or (row["hero"], row["opening"]) != (h, s):
            raise ValueError("source changed")
        return row
    c, e = settings(ACTOR, h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    j = locate(g)
    row = {"hero": h, "opening": s, "source": src, "status": "missing"}
    if j is not None:
        _, idx, n = g["trace54"][j]
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "map"
            c[5:7] = ["sweep", p, str(j)]
            e.update(SPIRE_FORK53="9", SPIRE_REPS53="3")
            ref, *arms = map(json.loads, execute(c, e).stdout.splitlines())
            r = next(z for z in decode(p) if z["index"] == j)
        first = offset(g, j, False)
        if (
            r["a"] != idx
            or r["n_classes"] != n
            or r["dtype"] != 9
            or ref["trace54"] != g["trace54"]
            or any(arms[idx][k] != g[k] for k in ("floor", "won", "deck", "bosses"))
            or [a["fork"] for a in arms]
            != [[j, 1, u, i, n] for u in range(3) for i in range(n)]
            or any(
                a["retry"]
                or a["practice"]
                or any(a["bosses"][str(q)] != g["bosses"][str(q)] for q in range(first))
                for a in arms
            )
        ):
            raise ValueError("invalid map intervention")
        paths = arms[n:]
        if any("cap" in a for a in arms):
            row["status"] = "cap"
        else:
            returns = np.array([pay(a, first) for a in paths]).reshape(
                2, n, len(FIELDS)
            )
            elite = [
                int(a["bosses"][str(first)]["room"] == "elite")
                if str(first) in a["bosses"]
                else 0
                for a in paths
            ]
            np.savez_compressed(dest.with_suffix(".npz"), **r)
            row.update(
                status="ok",
                returns=returns.tolist(),
                observed=[min(3, len(a["bosses"]) - first) for a in paths],
                elite=np.array(elite).reshape(2, n).mean(0).tolist(),
                snapshot=digest(dest.with_suffix(".npz")),
            )
    dest.with_suffix(".tmp").write_text(encode(row))
    dest.with_suffix(".tmp").replace(dest)
    return row


def matched_returns(row):
    values = np.array(row["returns"], dtype=float)
    obs = np.asarray(row["observed"]).reshape(2, len(row["elite"]))
    values[:, :, -3:] *= obs[:, :, None] / 3
    return values


def report(rows):
    import torch

    from g82_gate import actor, predict

    torch.set_num_threads(1)
    out = {}
    for h in HEROES:
        data = []
        for row in rows:
            if row["hero"] != h or row["status"] != "ok":
                continue
            f = ROOT / f"{h}-{row['opening']}.npz"
            if digest(f) != row["snapshot"]:
                raise ValueError("snapshot changed")
            with np.load(f, allow_pickle=False) as z:
                snap = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
            data.append((row, snap))
        p = {
            k: predict(actor(k), data)
            for k in (ACTOR, "strict", "full", "win", "base", "bare")
        }
        for q, (_, r) in zip(p[ACTOR], data, strict=True):
            logits = r["logits"]
            v = np.exp(logits - logits.max())
            if not np.allclose(q, v / v.sum(), atol=3e-5, rtol=0):
                raise ValueError("actor mismatch")
        d = {}
        for left, right in (
            ("full", "strict"),
            ("strict", "prior"),
            ("full", "win"),
            ("full", "bare"),
        ):
            gaps = []
            for (row, _), q, r in zip(data, p[left], p[right], strict=True):
                v = matched_returns(row).mean(0)
                g = dict(zip(FIELDS, ((q - r) @ v).tolist(), strict=True))
                g.update(
                    elite=float((q - r) @ row["elite"]),
                    tv=float(np.abs(q - r).sum() / 2),
                    flip=int(q.argmax() != r.argmax()),
                )
                gaps.append(g)
            d[left + "-" + right] = {k: paired([g[k] for g in gaps]) for k in gaps[0]}
        out[h] = {
            **summary([cross_score(matched_returns(r)) for r, _ in data]),
            "paired": d,
            "options": sum(len(q) for q in p[ACTOR]),
            "caps": sum(r["hero"] == h and r["status"] == "cap" for r in rows),
        }
    return out


def main(workers, only):
    ROOT.mkdir(exist_ok=True)
    ids = range(START, START + COUNT)
    assert set(ids).isdisjoint(TEST)
    src = {"code": digest(Path(__file__)), "actor": stamp(ACTOR)}
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(collect, [(h, s, src) for s in ids for h in HEROES]))
    if not only:
        doc = {
            **src,
            "heroes": report(rows),
            "actors": {k: stamp(k) for k in ("full", "strict", "win", "bare", "base")},
        }
        Path("results/graph82-map.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), len(sys.argv) > 2)
