"""Replay the last reward before each Act 2 boss without conditioning on a card name."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g76_schedule import HOLD
from g82_exam import score
from g82_play import settings, stamp
from g83_screen import inputs
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g83")
R = 4
METRICS = ("target", "arrived", "joy", "boss_j", "win")


def trial(g, first):
    fights = [g["bosses"][str(i)] for i in range(first, len(g["bosses"]))]
    b = next((v for v in fights if v["act"] == 2 and v["room"] == "boss"), None)
    return [
        int(b is not None and b["cleared"]),
        int(b is not None),
        evaluate(g, full=True)["joy"],
        score(b) if b else 0,
        int(g["won"]),
    ]


def evaluate_choices(scores, p):
    prob = np.asarray(p, dtype=float)
    y = np.asarray(scores, dtype=float)
    if (
        y.shape != (R, len(p), len(METRICS))
        or len(p) < 2
        or np.any(prob < 0)
        or not np.isclose(prob.sum(), 1)
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid menu")
    results = {
        "policy": prob @ y.mean(0),
        "uniform": y.mean((0, 1)),
        "any": y[:, :, 0].max(1).mean(),
        "varies": np.ptp(y[:, :, 0], axis=1).mean(),
    }
    for key, v in (
        ("target", y[:, :, 0]),
        ("joy", y[:, :, 2]),
        ("joint", y[:, :, 2] + y[:, :, 4]),
        ("boss_j", y[:, :, 3]),
    ):
        # Leave out one continuation from all ranking computations, then rotate.
        held = []
        for i in range(R):
            est = np.delete(v, i, axis=0).mean(0)
            top = np.isclose(est, est.max(), atol=1e-10, rtol=0)
            held.append((top / top.sum() - prob) @ y[i])
        results[key] = np.mean(held, axis=0)
    return {
        k: (dict(zip(METRICS, v.tolist(), strict=True)) if v.ndim else float(v))
        for k, v in results.items()
    }


def study(row):
    h, s, _, history, _ = row
    at = next(
        (
            i
            for i in reversed(range(len(history)))
            if history[i][0] == 10 and history[i][2] > 1
        ),
        None,
    )
    output = {"hero": h, "opening": s, "status": "missing"}
    if at is None:
        return output
    cut = history[:at]
    cmd, e = settings("strict", h, s, False)
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "menu"
        cmd[5:7] = ["sweep", p, str(at)]
        e.update(
            SPIRE_PREFIX62=encode(cut),
            SPIRE_FORK53="10",
            SPIRE_REPS53=str(R + 1),
            SPIRE_TRAIL54="1",
        )
        g, *arms = map(json.loads, execute(cmd, e).stdout.splitlines())
        snap = next(x for x in decode(p) if x["index"] == at)
    first = offset(g, at, False)
    n = snap["n_classes"]
    chosen = snap["a"]
    if (
        g["trace54"][:at] != cut
        or g["restart62"] != at
        or n != history[at][2]
        or any(g[k] != arms[chosen][k] for k in ("floor", "deck", "won", "bosses"))
    ):
        raise ValueError("wrong restart")
    act = arms[0]["fork"][1]
    if act != 2:
        return output
    if [a["fork"] for a in arms] != [
        [at, act, u, i, n] for u in range(R + 1) for i in range(n)
    ] or any(
        a["practice"]
        or a["retry"]
        or any(a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(first))
        for a in arms
    ):
        raise ValueError("invalid fork")
    # The original stream only checks exact replay. It never scores any choice.
    scores = np.array([trial(a, first) for a in arms[n:]]).reshape(R, n, len(METRICS))
    logits = snap["logits"]
    p = np.exp(logits - logits.max())
    output.update(
        status="ok",
        options=n,
        caps=sum("cap" in a for a in arms[n:]),
        out=evaluate_choices(scores, p / p.sum()),
    )
    return output


def summarize(rows):
    data = [r for r in rows if r["status"] == "ok"]
    return {
        "total": len(rows),
        "n": len(data),
        "options": sum(r["options"] for r in data),
        "caps": sum(r["caps"] for r in data),
        "means": {k: paired([r["out"][k] for r in data]) for k in ("any", "varies")},
        "methods": {
            k: {t: paired([r["out"][k][t] for r in data]) for t in METRICS}
            for k in ("policy", "uniform", "target", "joy", "joint", "boss_j")
        },
    }


def main(n):
    BASE.mkdir(exist_ok=True)
    jobs = inputs()
    dest = BASE / "draft.jsonl"
    doc = {
        "code": digest(Path(__file__)),
        "actor": stamp("strict"),
        "panel": digest(HOLD),
        "reps": R,
    }
    done = []
    if dest.exists():
        with dest.open() as f:
            if next(f).strip() != encode(doc):
                raise ValueError("stale inputs")
            done = list(map(json.loads, f))
    with dest.open("a") as f, ThreadPoolExecutor(n) as pool:
        if not f.tell():
            print(encode(doc), file=f)
        for r in pool.map(study, jobs[len(done) :]):
            done.append(r)
            print(encode(r), file=f, flush=True)
            if len(done) % 32 == 0:
                print(len(done), flush=True)
    if [(r["hero"], r["opening"]) for r in done] != [tuple(r[:2]) for r in jobs]:
        raise ValueError("wrong jobs")
    doc.update(
        log=digest(dest),
        heroes={h: summarize([r for r in done if r["hero"] == h]) for h in HEROES},
    )
    Path("results/graph83-draft.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
