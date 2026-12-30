"""Check scratch lineage, training exposure and paired A10 outcomes."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g85_conflict import coverage
from g86_picks import common_size
from g87_schedule import curriculum
from g88_bank import load
from g91_report import COMMUNITY, LEXICON, ROOT, describe
from g92_match import measure
from g92_policy import REPEATS
from g92_report import training as parent_training
from g92_signal import influence
from g93_report import conditional_graph, distribution, forks
from g93_report import extra as inherited
from g94_report import fork_signal, split_evidence
from g97_bank import bank, config
from g97_bank import plan as nav_schedule
from g97_eval import file, read
from g97_joint import EXTRA, jobs, schedule, sources
from g97_nav import OUT
from g97_play import ARMS, BASE, KEYS, NEW, PAIRS, PARENT, TEST, home, stamp
from v8_collect import digest


def extension(k, plan):
    root = home(k)
    info = json.loads((root / "complete.json").read_text())
    path = root / "train.jsonl"
    if (
        info["actor"] != k
        or info["files"] != sources(k)
        or info["log"] != digest(path)
        or info["weights"] != identity(root / "step152")
        or info["tensor"] != digest(root / "step152/scratch.pt")
    ):
        raise ValueError("changed continuation")
    batches = list(map(json.loads, path.read_text().splitlines()))
    parent = identity(PARENT / "step128")
    if (
        len(batches) != EXTRA
        or batches[0]["source"] != parent
        or any(info["weights"][t] == parent[t] for t in ("combat", "build"))
    ):
        raise ValueError("bad transfer")
    starts = Counter()
    wins = Counter()
    branches = Counter()
    for i, b in enumerate(batches, 104):
        t = b["transfer"]
        if (
            b["step"] != i + 25
            or b["reward"] != "(J+W)/2"
            or not np.isfinite(b["maxerr"])
            or b["maxerr"] > 5e-4
            or len(t["conditional"]) != REPEATS
            or not np.isfinite(t["conditional"]).all()
            or not b["steps"]
        ):
            raise ValueError("partial training")
        for pair, job in zip(b["paired"], jobs(root, plan, i), strict=True):
            _, h, s, stream, cut, _, kind, mode, _ = job
            if (
                pair[:5] != [h, s, stream, kind, len(cut)]
                or pair[6] != (mode == "raw")
                or s in TEST
            ):
                raise ValueError(("unpaired opening", i, pair, kind, mode))
            cell = h + ("/restored" if cut else "/fresh")
            starts[cell] += 1
            wins[cell] += pair[5]
        for rec in b["all_forks"].values():
            branches.update(rec)
    if branches["wins"] != sum(wins.values()):
        raise ValueError("inconsistent wins")
    info.update(
        parent=parent,
        updates=len(batches),
        starts=starts,
        wins=wins,
        branches=branches,
        maxerr=max(x["maxerr"] for x in batches),
        excluded=sum(x["fixed"] for x in batches),
        fork_signal=fork_signal(batches),
        split={h: split_evidence(batches, h) for h in HEROES},
        labels={h: influence(batches, h) for h in HEROES},
        menus={h: forks(batches, h) for h in HEROES},
    )
    return info


def verify_training():
    plan = schedule()
    train = {s for group in curriculum() + plan for _, s, *_ in group}
    train.update(r["opening"] for r in load())
    menu = [r[2] for r in nav_schedule()]
    if (
        len(set(menu)) != len(menu)
        or len(TEST) != len(set(TEST))
        or len(TEST) != 1000
        or (train | set(menu)) & set(TEST)
    ):
        raise ValueError("split overlap")
    bank()
    nav = json.loads(OUT.read_text())
    if nav["input"] != config() or nav["menu_file"] != digest(BASE / "menus.jsonl"):
        raise ValueError("bank drift")
    for key in ("terminal", "bridge"):
        m = nav["models"][key]
        root = BASE / ("nav_" + key)
        if (
            m != json.loads((root / "training.json").read_text())
            or m["parent"] != digest(PARENT / "step128/scratch.pt")
            or m["weights"] != identity(root)
            or m["tensor"] != digest(root / "scratch.pt")
            or m["bank"] != nav["menu_file"]
            or m["code"] != digest(Path("g97_nav.py"))
        ):
            raise ValueError("changed navigation model")
    data = {k: parent_training(k) for k in ("binary", "practice")}
    if (
        data["binary"]["weights"]["0"] != data["practice"]["weights"]["0"]
        or data["practice"]["weights"]["128"] != identity(PARENT / "step128")
        or data["practice"]["weights"]["64"] != identity(home("base") / "step64")
    ):
        raise ValueError("init or stage drift")
    data.update({k: extension(k, plan) for k in NEW})
    return data


def extra(r):
    res = r["resource48"]
    return inherited(r) | {
        "elite_loss": int(r["stop"] == "1_elite" and not r["act1"]),
        "boss_loss": int(r["stop"] == "1_boss" and not r["act1"]),
        "ending_size": r["size"],
        "draft_actions": len(r["picks"]),
        **{k: res.get(k, 0) for k in ("map", "camp", "heal", "smith")},
    }


def save(tag, value):
    p = ROOT / ("graph97" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def study():
    train = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph97-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g97_audit.py")):
        raise ValueError("invalid audit")
    results = {k: read(k) for k in ARMS}
    files = {k: digest(file(k)) for k in ARMS}
    save(
        "usage",
        {
            k: {"records": files[k], "heroes": {h: use(rs) for h, rs in by.items()}}
            for k, by in results.items()
        },
    )
    panel = json.loads(COMMUNITY.read_text())["community"]
    lex = json.loads(LEXICON.read_text())
    vocab = load_vocab()
    picks = {
        "source": files["full"],
        "community": digest(COMMUNITY),
        "files": files,
        "lexicon": digest(LEXICON),
    }
    summary = {
        "source": digest(Path(__file__)),
        "analyses": {
            s: digest(Path(s))
            for s in ("g94_report.py", "g92_signal.py", "g92_match.py", "g93_report.py")
        },
        "training": train,
        "navigation": digest(OUT),
        "camp": digest(ROOT / "graph97-camp.json"),
        "locks": locks,
        "files": files,
        "audit": digest(audit),
    }
    for h in HEROES:
        blocks = {k: rs[h] for k, rs in results.items()}
        names = list(panel[h])
        fields = names + ["skip"]
        picks[h] = {
            "fields": fields,
            "support": conditional_graph(blocks["full"], names, vocab, lex),
            "fixed_full": measure(blocks["full"], names, vocab),
            "counts": {
                k: counts(rs, names, vocab).sum(0).astype(int).tolist()
                for k, rs in blocks.items()
            },
            "graph": {k: coverage(blocks[k], lex) for k in KEYS},
            "common_size": {
                a + "-" + b: common_size(blocks[a], blocks[b]) for a, b in PAIRS
            },
        }
        stats = {k: [extra(x) for x in rs] for k, rs in blocks.items()}
        summary[h] = {
            "reward": {k: distribution(rs) for k, rs in blocks.items()},
            "cells": {k: describe(rs, stats[k]) for k, rs in blocks.items()},
            "comparisons": {
                a + "-" + b: {
                    t: paired(
                        [x[t] - y[t] for x, y in zip(stats[a], stats[b], strict=True)]
                    )
                    for t in stats[a][0]
                }
                for a, b in PAIRS
            },
        }
    summary["picks"] = save("choices", picks)
    save("", summary)
    print("Verified", len(ARMS) * len(HEROES) * len(TEST), "starts")


if __name__ == "__main__":
    study()
