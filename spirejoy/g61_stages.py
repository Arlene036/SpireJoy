"""Supplementary J-only and strict J plus win checkpoints on the same A10 panel."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, STREAM, encode, identity
from g28_eval import contrast
from g50_gain import counts
from g53_screen import execute
from g56_policy import MID
from g57_play import info as prefix
from g57_policy import path as pre
from g59_policy import info, path
from g60_pilot import configure
from g61_eval import file, read
from g61_policy import BASE, END, FIRST, TEST
from joyrm.settled30 import evaluate
from v8_collect import digest

FOLDERS = {
    "pre": pre("strict", MID),
    "strict192": path("strict"),
    "strict": BASE / "strict" / f"step{END}",
}
METRICS = ("won", "act1", "act2", "complete_j", "floor", "high", "cap")


def validate():
    from g61_strict import INITIAL, ROOT, inputs

    m = json.loads((ROOT / "training.json").read_text())
    if (
        m["source"] != inputs()
        or m["history"] != digest(ROOT / "train.jsonl")
        or m["weights"][str(INITIAL)] != identity(FOLDERS["strict192"])
    ):
        raise ValueError("wrong provenance")
    for step in (INITIAL, FIRST, END):
        f = ROOT / f"step{step}"
        if m["weights"][str(step)] != identity(f) or m["tensors"][str(step)] != digest(
            f / "scratch.pt"
        ):
            raise ValueError("changed weights")
    rows = list(map(json.loads, (ROOT / "train.jsonl").read_text().splitlines()))
    for i, x in zip(range(INITIAL, END), rows, strict=True):
        if (
            x["step"] != i + 1
            or x["maxerr"] > 5e-4
            or x["total"] != 32
            or (i in (INITIAL, FIRST) and x["start"] != m["weights"][str(i)])
        ):
            raise ValueError("missing steps")
    return {
        **m,
        "sums": {
            k: sum(r[k] for r in rows)
            for k in (
                "total",
                "won",
                "caps",
                "sweeps",
                "options",
                "steps",
                "winning_options",
            )
        },
    }


def settings(k, h, s):
    return configure(FOLDERS[k], h, s, STREAM, "unit")


def stamp(k):
    info("strict")
    prefix("strict")
    cmd, _ = settings(k, "Silent", TEST[0])
    return {
        "key": k,
        "weights": identity(FOLDERS[k]),
        "code": digest(Path(__file__)),
        "binary": digest(cmd[0]),
        "table": digest(cmd[-1]),
    }


def sample(job):
    k, h, s = job
    cmd, env = settings(k, h, s)
    raw = execute(cmd, env).stdout
    g = json.loads(raw)
    if (
        g["retry"]
        or g["practice"]
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
        or (("cap" in g or g["won"]) and raw != execute(cmd, env).stdout)
    ):
        raise ValueError("unverified game")
    x = evaluate(g, full=True)
    high = 0
    if x["won"]:
        from pulse_reward import Pulse

        p = Pulse(h)
        final = {
            i: b
            for i, b in g["bosses"].items()
            if b["act"] == 3 and b["room"] == "boss"
        }
        if len(final) != 2:
            raise ValueError("missing last encounter")
        high = int(p.target({"won": True, "bosses": final}) >= p.reference["cut"])
    return {
        "opening": s,
        "hero": h,
        "won": int(x["won"]),
        "floor": g["floor"],
        "complete_j": x["joy"],
        "act1": int(x["acts"] > 0),
        "act2": int(x["acts"] > 1),
        "picks": g["picks"],
        "high": high,
        "cap": int("cap" in g),
    }


def load(k):
    with file(k).open() as src:
        if json.loads(next(src)) != stamp(k):
            raise ValueError("wrong checkpoint")
        rs = list(map(json.loads, src))
    if [(r["opening"], r["hero"]) for r in rs] != [
        (s, h) for s in TEST for h in HEROES
    ]:
        raise ValueError("wrong panel")
    return {h: [r for r in rs if r["hero"] == h] for h in HEROES}


def run(k, n):
    if not file(k).exists():
        tmp = file(k).with_suffix(".partial")
        with ThreadPoolExecutor(n) as pool, tmp.open("w") as f:
            print(encode(stamp(k)), file=f)
            for r in pool.map(sample, [(k, h, s) for s in TEST for h in HEROES]):
                print(encode(r), file=f, flush=True)
        tmp.replace(file(k))
    print(k, [(h, sum(r["act1"] for r in v)) for h, v in load(k).items()], flush=True)


def merge():
    m = validate()
    vocab = load_vocab()
    data = {k: load(k) for k in FOLDERS}
    data.update({k: read(k) for k in ("win", "full", "ppo")})
    out = {
        "training": m,
        "files": {k: digest(file(k)) for k in data},
        "script": digest(Path(__file__)),
        "summary": {
            k: {
                h: {
                    "n": len(rs),
                    "menus": sum(len(r["picks"]) for r in rs),
                    "skip": sum(
                        opts[i][0] == 18 for r in rs for _, _, opts, i, _ in r["picks"]
                    ),
                    "picks": counts(rs, vocab),
                    **{tag: sum(r[tag] for r in rs) for tag in METRICS},
                }
                for h, rs in by.items()
            }
            for k, by in data.items()
        },
        "paired": {
            a + "-" + b: {h: contrast(data[a][h], data[b][h], METRICS) for h in HEROES}
            for a, b in (
                ("pre", "win"),
                ("strict192", "pre"),
                ("strict", "strict192"),
                ("strict", "pre"),
                ("strict", "win"),
                ("full", "strict"),
                ("ppo", "strict"),
            )
        },
    }
    Path("results/graph61-stages.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        for key in sys.argv[2:]:
            run(key, int(sys.argv[1]))
