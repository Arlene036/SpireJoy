"""Independent replays. Separate visible hand renewal from reuse in a productive play."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g111_receipts as audit
from g26_eval import encode
from g108_receipts import audit_totals
from g111_receipts import one as replay
from g119_receipts import observe as original
from g122_gain import adjusted
from g124_play import BASE, TEST, file, gains, read, settings, stamp
from joyrm.settled30 import credit, scalar, window
from joyrm.tail124 import score
from v8_collect import digest


def observe(g, opening):
    records, totals = original(g)
    fights = g["bosses"]
    history = []
    drops = net_drops = opportunities = 0
    for i in range(len(fights)):
        b = fights[str(i)]
        v = scalar(credit(b, limit=window(b, True))[0])
        if len(history) >= 4 and history[-4][0] == b["act"] and b["cleared"]:
            opportunities += 1
            if history[-4][1] and history[-4][2] > v + 1e-9:
                drops += 1
                prior = score(history, False)["late"]
                after = score([*history, (b["act"], True, v)], False)["late"]
                net_drops += int(after < prior - 1e-9)
        history.append((b["act"], b["cleared"], v))
    measures = score(history, g["won"])
    measures.update(drops=drops, net_drops=net_drops, opportunities=opportunities)
    for key, val in measures.items():
        totals[f"run/{opening}/{key}"] = val
    return records, totals


def finalize(k, result):
    runs = {}
    for h, counts in result["quality"].items():
        runs[h] = {
            s: {
                label: counts.pop(f"run/{s}/{label}")
                for label in (
                    "L",
                    "K",
                    "J",
                    "standard",
                    "late",
                    "drops",
                    "net_drops",
                    "opportunities",
                )
            }
            for s in TEST
        }
    target = BASE / (k + "-scores.json")
    target.write_text(encode(runs))
    result["scores"] = digest(target)

    audit_totals(result["strikes"])
    for f in (
        "g124_receipts.py",
        "joyrm/tail124.py",
        "g119_receipts.py",
        "g118_receipts.py",
        "g56_policy.py",
        "g122_gain.py",
        "g117_receipts.py",
        "g116_receipts.py",
        "g114_receipts.py",
        "joyrm/late115.py",
    ):
        result["dependencies"][f] = digest(Path(f))
    Path(f"results/graph124-{k}-receipts.json").write_text(encode(result) + "\n")


def cold_offset(scores, actor):
    # trace-cal stores (raw + search offset) / T. Subtract offset / T
    # to recover bare logits at the same temperature before softmax.
    return adjusted(scores, gains(actor)) / 0.30


def one(job):
    actor, row, _ = job
    _, env = settings(actor, row["hero"], row["opening"], False)
    if env["SPIRE_FAMILIES60"] != "0.30,1,1":
        raise ValueError("mismatched combat temperature")
    with (
        patch.object(
            audit.cases.tracker, "offset", lambda scores: cold_offset(scores, actor)
        ),
        patch.object(audit, "observe", lambda g: observe(g, row["opening"])),
    ):
        return replay(job)


def binding():
    return patch.multiple(
        audit,
        observe=observe,
        one=one,
        file=file,
        read=read,
        settings=settings,
        stamp=stamp,
        finalize=finalize,
    )


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for k in sys.argv[2:]:
            audit.report(k, int(sys.argv[1]))
