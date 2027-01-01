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
from g119_receipts import observe
from g122_gain import adjusted
from g122_suite import file, gains, read, settings, stamp
from v8_collect import digest


def finalize(k, result):
    audit_totals(result["strikes"])
    for f in (
        "g122_receipts.py",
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
    Path(f"results/graph122-{k}-receipts.json").write_text(encode(result) + "\n")


def cold_offset(scores, actor):
    # trace-cal stores (raw + search offset) / T. Subtract offset / T
    # to recover bare logits at the same temperature before softmax.
    return adjusted(scores, gains(actor)) / 0.30


def one(job):
    actor, row, _ = job
    _, env = settings(actor, row["hero"], row["opening"], False)
    if env["SPIRE_FAMILIES60"] != "0.30,1,1":
        raise ValueError("mismatched combat temperature")
    with patch.object(
        audit.cases.tracker, "offset", lambda scores: cold_offset(scores, actor)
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
