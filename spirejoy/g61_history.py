"""Two known historical examples. Excluded from all training and main estimates."""

import json
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g54_choices import events_after
from g61_play import BOOST, settings, stamp
from g61_policy import TEST
from joyrm.settled30 import evaluate
from v8_collect import digest

ACTORS = ("base", "ppo", "flat", "full")
EXAMPLES = {"Ironclad": 161100230, "Silent": 161300120}


def check(k, h, s, vocab):
    if s in TEST:
        raise ValueError("historical example in test")
    cmd, env = settings(k, h, s, False)
    env["SPIRE_RELATION"] = str(BOOST)
    raw = execute(cmd, env).stdout
    g = json.loads(raw)
    if raw != execute(cmd, env).stdout or g["retry"] or g["practice"] or "cap" in g:
        raise ValueError("unexpected replay")
    if any(
        abs(b - 4 * (1.2 * x[0] + 0.8 * x[4])) > 1e-5
        for _, _, bonus, _, edge, _ in g["kg"]
        for b, x in zip(bonus, edge, strict=True)
    ):
        raise ValueError("wrong multiplier")
    p = evaluate(g, full=True)
    offers = [
        (
            f,
            [vocab[v][1].removesuffix("_CARD") if t == 17 else "skip" for t, v in opts],
            i,
        )
        for _, f, opts, i, _ in g["picks"]
    ]
    card = "MASTER_PLANNER"
    logs = [v for b in g["bosses"].values() if (v := events_after(b, card)) is not None]
    return {
        "won": int(g["won"]),
        "floor": g["floor"],
        "size": len(g["deck"]),
        "joy": p["joy"],
        "offered_at": [f for f, opts, _ in offers if card in opts],
        "picked_at": [f for f, opts, i in offers if opts[i] == card],
        "played_fights": len(logs),
        "later_discards": sum(a["discard_events"] for a in logs),
        "marked": sum(a["proven_mark"] for a in logs),
        "floor16": [opts[i] for f, opts, i in offers if f == 16],
    }


def main():
    vocab = load_vocab()
    d = {
        "code": digest(Path(__file__)),
        "multiplier": digest(BOOST),
        "locks": {k: stamp(k) for k in ACTORS},
    }
    for h, s in EXAMPLES.items():
        d[h] = {k: check(k, h, s, vocab) for k in ACTORS}
        print(h, d[h], flush=True)
    if not d["Ironclad"]["base"]["won"] or d["Silent"]["base"]["picked_at"] != [16]:
        raise ValueError("history not reproduced")
    Path("results/graph61-history.json").write_text(encode(d) + "\n")


if __name__ == "__main__":
    main()
