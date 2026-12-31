"""Continue joint training with paired combat curricula."""

import sys
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import g89_collect
import g97_joint as parent
from g81_bank import BANK
from g81_reach import OUT as REACHED
from g92_policy import Practice
from g98_play import navdir
from g98_train import verify_counts
from g101_runner import BIN
from g102_schedule import schedule
from g103_play import BASE, NEW, TEST, configure, route
from joyrm.paired103 import score
from v8_collect import digest

original_sources = parent.sources


def compare(data, variant):
    result = {}
    for meta, seq in data:
        if abs(meta["joy"] - meta[variant]) > 1e-9:
            raise ValueError("wrong main return")
        for r in seq:
            if "branches" not in r:
                continue
            key = meta["hero"] + ("/combat" if r["is_combat"] else "/build")
            c = result.setdefault(key, Counter())
            opts = r["branches"]
            if len(opts) != r["n_classes"]:
                raise ValueError("missing action")
            arms = [v["streams"] for v in opts]
            for v, a in zip(opts, arms, strict=True):
                if (
                    any(x["joy"] != x[variant] for x in a)
                    or abs(v["joy"] - sum(x[variant] for x in a) / len(a)) > 1e-9
                ):
                    raise ValueError("wrong branch return")
            c.update(menus=1, actions=len(opts), rollouts=sum(map(len, arms)))
            best = {}
            for method in ("old", "full", "peak"):
                returns = [
                    sum(x["won"] + x[method] for x in a) / (2 * len(a)) for a in arms
                ]
                best[method] = {
                    i for i, x in enumerate(returns) if max(returns) - x <= 1e-7
                }
                c[method + "_ties"] += int(len(best[method]) == len(arms))
                if method != "old":
                    c[method + "_switch"] += int(best["old"].isdisjoint(best[method]))
            for a in arms:
                for x in a:
                    c["terminal_difference"] += int(abs(x["old"] - x[variant]) > 1e-7)
    return result


def nav(_):
    return navdir("fixed")


def sources(k):
    with patch.object(parent, "navdir", nav):
        files = original_sources(k)
    names = [
        "GRAPH103_PLAN.md",
        "g103_train.py",
        "g103_play.py",
        "joyrm/paired103.py",
        "joyrm/scratch27.py",
        "v9_score.py",
        "g102_train.py",
        "g102_schedule.py",
        REACHED,
        BANK,
        "g81_reach.py",
        "g81_bank.py",
        "g101_runner.py",
        "g101_screen.py",
        "g102_play.py",
        "g98_train.py",
        "g98_play.py",
        "g98_runner.py",
        "g84_policy.py",
        "g89_policy.py",
        "g92_policy.py",
        BIN,
        nav(k) / "training.json",
    ]
    return files | {str(p): digest(Path(p)) for p in names}


def run(k, n):
    if k not in NEW:
        raise ValueError(k)

    class Tutor(Practice):
        def learn(self, data, i):
            t = super().learn(data, i)
            counts = Counter()
            for _, seq in data:
                for r in seq:
                    counts.update(verify_counts(r, True))
            roots = {}
            for meta, seq in data:
                if (
                    not meta["kind"].startswith("lead")
                    or not seq
                    or "branches" not in seq[0]
                ):
                    continue
                r = seq[0]
                out = [v["streams"][0] for v in r["branches"]]
                if len(out) != r["n_classes"] or len(out) < 2 or not r["is_combat"]:
                    raise ValueError("bad combat intervention")
                roots[meta["hero"] + "/" + meta["kind"]] = {
                    "assisted": not meta["raw"],
                    "outcomes": [
                        [a["won"], a["joy"], a["next_clear"], a["local"]] for a in out
                    ],
                }
            if len(roots) != 4:
                raise ValueError("incomplete paired intervention")
            return dict(
                t, copies=counts, combat_roots=roots, paired_scores=compare(data, k)
            )

    with (
        patch.object(g89_collect, "evaluate", partial(score, variant=k)),
        patch.multiple(
            parent,
            BASE=BASE,
            schedule=lambda: schedule("full"),
            TEST=TEST,
            NEW=NEW,
            route=route,
            configure=configure,
            Practice=Tutor,
            sources=sources,
            navdir=nav,
        ),
    ):
        parent.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
