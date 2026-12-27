"""Out-of-training challenge. Replay a documented delayed setup with a fresh stream."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g54_choices import REPS, events_after, result
from g56_policy import offset
from g62_eval import file, read, settings
from g62_search import score
from g65_panel import paired
from g77_runtime import settings as current
from g77_runtime import stamp
from v8_collect import digest
from v9_data import decode

FRESH = 128
CARD = "MASTER_PLANNER"


def original(folder):
    ref = Path("results/graph62-choices.json")
    picks = json.loads(ref.read_text())
    if digest(file("full")) != picks["source"] or picks["reps"] != REPS:
        raise ValueError("wrong discovery panel")
    (first,) = [v for name, h, v in picks["rows"] if name == CARD and h == "Silent"]
    vocab = load_vocab()
    ids = {
        i
        for i, (t, v) in vocab.items()
        if t == "card" and v.removesuffix("_CARD") == CARD
    }
    (r,) = [
        x
        for x in read("full")["Silent"]
        if any(o[a][0] == 17 and o[a][1] in ids for _, _, o, a, _ in x["picks"])
    ]
    cut = min(i for _, _, o, a, i in r["picks"] if o[a][0] == 17 and o[a][1] in ids)
    c, e = settings("full", "Silent", r["opening"], False)
    p = folder / "case.bin"
    c[5:7] = ["trace-cal", p]
    e.update(SPIRE_FORK53="1,2", SPIRE_REPS53=str(FRESH + REPS), SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if any(g[t] != r[t] for t in ("picks", "won", "floor")):
        raise ValueError("wrong factual run")
    for v in decode(p):
        j = v["index"]
        if j <= cut or v["dtype"] != 1:
            continue
        tokens = v["cat"][v["cls_tok"], 17]
        hit = np.isin(tokens, list(ids)) & np.isin(v["cls_kind"], [1, 2])
        if hit.any():
            break
    else:
        raise ValueError("no opportunity")
    (a,) = np.flatnonzero(hit).tolist()
    old = int(v["a"])
    _, f, turn, _, act, _table, _, _ = next(x for x in g["probes51"] if x[0] == j)
    m = len(hit)
    if a == old or [act, turn, m] != [first["act"], first["turn"], first["actions"]]:
        raise ValueError("wrong decision")
    return r["opening"], g["trace54"][:j], v, f, turn, a, old


def check(k, folder, case):
    opening, history, v, f, turn, a, old = case
    j = len(history)
    m = v["n_classes"]
    c, e = current(k, "Silent", opening, False)
    p = folder / (k + ".bin")
    c[5:7] = ["sweep", p, str(j)]
    e.update(
        SPIRE_PREFIX62=encode(history),
        SPIRE_STREAM="770210",
        SPIRE_FORK53="1,2",
        SPIRE_REPS53=str(FRESH),
        SPIRE_TRAIL54="1",
    )
    # 128 paired draws per action. One process for a whole arm can take minutes.
    result_rows = subprocess.run(
        c, env=e, capture_output=True, timeout=1200, check=True
    )
    g, *arms = map(json.loads, result_rows.stdout.splitlines())
    r = next(t for t in decode(p) if t["index"] == j)
    for field in ("cat", "cont", "cls_tok", "cls_kind"):
        np.testing.assert_array_equal(v[field], r[field])
    _, fight, lap, _, act, table, _, _ = next(x for x in g["probes51"] if x[0] == j)
    if (
        (f, turn) != (fight, lap)
        or g["trace54"][:j] != history
        or g["restart62"] != j
        or any(
            arms[r["a"]][key] != g[key] for key in ("deck", "bosses", "won", "floor")
        )
        or [x["fork"] for x in arms]
        != [[j, act, t, i, m] for t in range(FRESH) for i in range(m)]
        or any(
            x["practice"] or x["retry"] or ("cap" in x and x["cap"][0] != "turns")
            for x in arms
        )
    ):
        raise ValueError("unmatched continuation")
    y = np.array([result(x, f) for x in arms]).reshape(FRESH, m, 5)
    q = offset(table)
    z = r["logits"]
    rows = []
    vocab = load_vocab()
    for i, kind in enumerate(r["cls_kind"]):
        mask = np.arange(m) == i
        rec = [events_after(x["bosses"][str(f)], CARD) for x in arms[i::m]]
        if i == a and None in rec:
            raise ValueError("not played")
        rows.append(
            {
                "kind": int(kind),
                "card": vocab[int(r["cat"][r["cls_tok"][i], 17])][1]
                if kind in (1, 2)
                else None,
                "raw": score(z - q, mask)[0],
                "joint": score(z, mask)[0],
                "offset": float(q[i]),
                "fight": int(y[:, i, 0].sum()),
                "wins": int(y[:, i, 2].sum()),
                "joy": float(y[:, i, 3].mean()),
                "marks": sum(bool(x and x["proven_mark"]) for x in rec),
                "discard_to_auto": sum(bool(x and x["discard_to_auto"]) for x in rec),
            }
        )
    return {
        "policy": stamp(k),
        "options": rows,
        "fight_delta": paired(y[:, a, 0] - y[:, old, 0]),
        "joy_delta": paired(y[:, a, 3] - y[:, old, 3]),
    }


def main():
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        case = original(folder)
        reference = Path("results/graph62-followup.json")
        ref = json.loads(reference.read_text())
        if (ref["candidate"], ref["played"]) != case[-2:]:
            raise ValueError("different contrast")
        out = {
            "code": digest(Path(__file__)),
            "previous": digest(reference),
            "reps": FRESH,
            "stream": 770210,
            "candidate": case[-2],
            "played": case[-1],
            "arms": {},
        }
        with ThreadPoolExecutor(2) as pool:
            futures = {
                k: pool.submit(check, k, folder, case) for k in ("full", "strict")
            }
            for k, task in futures.items():
                out["arms"][k] = task.result()
                print(k, out["arms"][k]["fight_delta"], flush=True)
        Path("results/graph77-challenge.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
