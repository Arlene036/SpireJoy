"""Exploratory inference-only check of a stronger graph on the same openings."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g44_report import graph_effect
from g53_screen import execute
from g60_eval import file, read
from g60_play import settings, stamp
from g60_policy import BASE, TEST
from g60_stages import METRICS
from joyrm.settled30 import evaluate
from v8_collect import digest

CONFIG = BASE / "boost.json"


def run(task):
    h, s = task
    cmd, env = settings("full", h, s, False)
    env["SPIRE_RELATION"] = str(CONFIG)
    raw = execute(cmd, env).stdout
    g = json.loads(raw)
    if (
        g["practice"]
        or g["retry"]
        or ("cap" in g and (g["cap"][0] != "turns" or raw != execute(cmd, env).stdout))
    ):
        raise ValueError("invalid graph run")
    r = evaluate(g, full=True)
    high = 0
    if g["won"]:
        from pulse_reward import Pulse

        bosses = {
            k: b
            for k, b in g["bosses"].items()
            if b["act"] == 3 and b["room"] == "boss"
        }
        if len(bosses) != 2 or raw != execute(cmd, env).stdout:
            raise ValueError("unverified victory")
        pulse = Pulse(h)
        value = pulse.target({"won": True, "bosses": bosses})
        high = int(value >= pulse.reference["cut"])
        (BASE / f"boost-win-{h}-{s}.json").write_bytes(
            raw if isinstance(raw, bytes) else raw.encode()
        )
        print("replayed", h, s, value, pulse.reference["cut"], high, flush=True)
    for _, _, bonus, _, edges, _ in g["kg"]:
        if any(
            abs(x - 4 * (1.2 * e[0] + 0.8 * e[4])) > 1e-5
            for x, e in zip(bonus, edges, strict=True)
        ):
            raise ValueError("incorrect graph weight")
    return {
        "opening": s,
        "high": high,
        "won": int(g["won"]),
        "floor": g["floor"],
        "act1": int(r["acts"] >= 1),
        "act2": int(r["acts"] >= 2),
        "complete_j": r["joy"],
        "picks": g["picks"],
        "cap": int("cap" in g),
    }


def cell(rows, vocab):
    offered, chosen = Counter(), Counter()
    skipped = 0
    for row in rows:
        for _, _, menu, a, _ in row["picks"]:
            names = [
                vocab[c][1].removesuffix("_CARD") if t == 17 else None for t, c in menu
            ]
            offered.update(set(names) - {None})
            if names[a] is not None:
                chosen[names[a]] += 1
            skipped += menu[a][0] == 18
    return {
        **{k: sum(x[k] for x in rows) for k in (*METRICS, "cap", "high")},
        "n": len(rows),
        "skip": skipped,
        "menus": sum(len(x["picks"]) for x in rows),
        "picks": {k: [chosen[k], v] for k, v in offered.items()},
    }


def main(n):
    src = stamp("full")
    edge = json.loads(
        Path(settings("full", "Silent", 0)[1]["SPIRE_RELATION"]).read_text()
    )
    coeff = [4 * v for v in edge["coefficients"]]
    CONFIG.write_text(encode({"coefficients": coeff}))
    out = {"source": src, "code": digest(Path(__file__)), "coefficients": coeff}
    vocab = load_vocab()
    with ThreadPoolExecutor(n) as pool:
        items = list(pool.map(run, [(h, s) for s in TEST for h in HEROES]))
    (BASE / "boost-results.jsonl").write_text(
        "".join(encode(row) + "\n" for row in items)
    )
    out["records"] = digest(BASE / "boost-results.jsonl")
    base = read("full")
    for i, h in enumerate(HEROES):
        rows = items[i::2]
        out[h] = {
            "flips": graph_effect(rows, base[h]),
            "paired": contrast(rows, base[h], METRICS),
            "summary": cell(rows, vocab),
        }
        print(h, out[h]["flips"], out[h]["summary"]["act1"], flush=True)
    if src != stamp("full"):
        raise ValueError("actor drift")
    out["file"] = digest(file("full"))
    Path("results/graph60-boost.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
