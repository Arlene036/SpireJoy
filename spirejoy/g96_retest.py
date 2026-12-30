"""Fresh random continuations of training draft forks that included a win."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g96_play import home, settings, stamp
from g96_schedule import NEW, planned
from joyrm.settled30 import evaluate
from v8_collect import digest

REPS = 16
OUT = Path("results/graph96-retest.json")


def promising(k):
    plan = planned(k)
    for b in list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))[
        64:
    ]:
        for m in b["outcomes"]:
            if m["phase"] not in ("late", "middle") or not any(
                x[0] for x in m["values"]
            ):
                continue
            (slot,) = [
                x
                for x in plan[b["step"] - 1]
                if x[0] == m["hero"] and x[1] == m["opening"] and len(x[3]) == m["at"]
            ]
            yield b["step"], m, slot[3]


def repeat(actor, m, cut):
    h, s, at = m["hero"], m["opening"], m["at"]
    n = m["options"]
    c, e = settings(actor, h, s, False)
    e.update(
        SPIRE_FORK53="10",
        SPIRE_REPS53=str(REPS),
        SPIRE_STREAM=str(962000000 + at),
        SPIRE_PREFIX62=encode(cut),
        SPIRE_TRAIL54="1",
    )
    with TemporaryDirectory() as d:
        c[5:7] = ["sweep", Path(d) / "trace", str(at)]
        g, *runs = map(json.loads, execute(c, e).stdout.splitlines())
    if (
        g["restart62"] != at
        or g["trace54"][:at] != cut
        or [a["fork"] for a in runs]
        != [[at, m["act"], j, v, n] for j in range(REPS) for v in range(n)]
        or any(a["practice"] or a["retry"] for a in runs)
    ):
        raise ValueError("invalid fork replay")
    (cards,) = [x[2] for x in g["picks"] if x[-1] == at]
    if [a for a, _ in cards] != m["kinds"]:
        raise ValueError("action drift")
    words = {i: name(t) for i, (kind, t) in vocab().items() if kind == "card"}
    return {
        "actor": actor,
        "menu": [
            words[i] if kind == 17 else "skip" if kind == 18 else f"action-{kind}"
            for kind, i in cards
        ],
        "wins": [sum(a["won"] for a in runs[i::n]) for i in range(n)],
        "joy": [
            float(np.mean([evaluate(a, full=True)["joy"] for a in runs[i::n]]))
            for i in range(n)
        ],
        "caps": sum("cap" in a for a in runs),
    }


def records(k, partial=False):
    for step, m, cut in promising(k):
        source = np.asarray(m["values"]).reshape(4, m["options"], 6)[:, :, 0]
        rec = {
            "step": step,
            "hero": m["hero"],
            "act": m["act"],
            "source_wins": source.sum(0).astype(int).tolist(),
            "chosen": m["chosen"],
        }
        for a in ["practice"] if partial else ["practice", k]:
            r = repeat(a, m, cut)
            if "menu" in rec and rec["menu"] != r["menu"]:
                raise ValueError("menu drift")
            rec["menu"] = r.pop("menu")
            rec[a] = r
        yield rec


def main():
    runs = {k: list(records(k)) for k in NEW}
    if any(not (home(k) / "complete.json").exists() for k in NEW):
        raise ValueError("incomplete")
    data = {
        "source": digest(Path(__file__)),
        "actors": {k: stamp(k) for k in (*NEW, "practice")},
        "logs": {k: digest(home(k) / "train.jsonl") for k in NEW},
        "repetitions": REPS,
        "rows": runs,
    }
    OUT.write_text(encode(data) + "\n")


if __name__ == "__main__":
    main()
