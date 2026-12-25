"""Reuse the frozen test statistics and audit every watched card's legal opportunities."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g22_eval as metrics
import g23_usage as use
from effect_rules import load_vocab
from g21_collect import digest, read, write
from g24_opportunities import BIN, TRACE, replay, summarize
from g25_run import ACTORS, FOLDER, MAIN, OUT, ROLES, TEST, config, prepare

RESULT = Path("results/graph25.json")


def report(action):
    def save(path, data):
        if path != RESULT and not path.name.startswith("graph22-"):
            raise ValueError("misrouted results")
        write(path.with_name(path.name.replace("graph22-", "graph25-")), data)

    with patch.multiple(metrics, **config(), DEST=RESULT, write=save):
        if action == "main":
            return metrics.report(False)
        if action == "parity":
            return metrics.parity()
        if action == "observe":
            return metrics.observations()
        raise ValueError("unknown evaluation")


def audit_arm(key, jobs):
    """Start from the fixed replay panel, with no policy overrides or substitutions."""
    location = FOLDER / key
    lock = prepare(key)
    vocab = load_vocab()
    watched = {"THRASH", "JUGGLING", "MASTER_PLANNER", "CORROSIVE_WAVE", "GRAND_FINALE"}
    summary = {h: {n: Counter() for n in sorted(watched)} for h in ROLES}

    def select():
        for s in TEST:
            for h in ROLES:
                (g,) = read(location / f"{h}-{s}.gz")
                if not g["won"]:
                    continue
                selected = {
                    vocab[opts[a][1]][1].removesuffix("_CARD")
                    for _, _, opts, a, _ in g["picks"]
                    if opts[a][0] == 17
                }
                held = {c.removesuffix("_CARD") for c, _ in g["deck"]}
                found = selected & held & watched
                if found:
                    yield h, s, found

    def replay_one(job):
        h, s, found = job
        game, decisions = replay(ACTORS[key], location, h, s)
        return h, {n: summarize(game, decisions, n)[0] for n in found}

    with ThreadPoolExecutor(jobs) as pool:
        for h, data in pool.map(replay_one, select()):
            for name, record in data.items():
                summary[h][name].update(record)
    write(
        OUT / f"legal-{key}.json",
        {
            "lock": lock,
            "observer": digest(TRACE),
            "binary": digest(BIN),
            "data": summary,
        },
    )


def usage():
    source = json.loads(RESULT.read_text())
    summaries = {}
    records = {}
    vocab = load_vocab()
    for k in MAIN:
        lock = prepare(k)
        legal = json.loads((OUT / f"legal-{k}.json").read_text())
        if (
            legal["lock"] != lock
            or source["locks"][k] != lock
            or legal["binary"] != digest(BIN)
            or legal["observer"] != digest(TRACE)
        ):
            raise ValueError("different actor or observer")
        records[k] = legal
        with patch.multiple(use, FOLDER=FOLDER, TEST=TEST):
            summaries[k] = {
                h: use.evaluate(k, h, source["cells"][k][h], vocab, []) for h in ROLES
            }
        for h, group in legal["data"].items():
            for name, v in group.items():
                u = summaries[k][h].get(name, {})
                if (
                    v.get("games", 0) != u.get("in_final", 0)
                    or v.get("draws", 0) != u.get("draw", 0)
                    or not 0
                    <= v.get("chosen", 0)
                    <= v.get("legal", 0)
                    <= v.get("observed", 0)
                    <= v.get("draws", 0)
                ):
                    raise ValueError("inconsistent exposure")
    write(Path("results/graph25-legal.json"), records)
    write(Path("results/graph25-usage.json"), summaries)


if __name__ == "__main__":
    if sys.argv[1] == "legal":
        audit_arm(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "usage":
        usage()
    else:
        for mode in sys.argv[1:]:
            report(mode)
