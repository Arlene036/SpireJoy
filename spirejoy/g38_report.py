"""Seed-paired summaries of held-out games, with provenance and action checks."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g34_report import seq_cell
from g34_sources import inspect as origins
from g37_credit import weight
from g37_report import cell as completed
from g37_report import choose
from g38_censor import replay_limit
from g38_design import (
    ARMS,
    OUT,
    PRE,
    RETEST,
    STEPS,
    TEST,
    assisted,
    ranking,
    temperature,
)
from g38_eval import METRICS, POLICIES, lock, read
from g38_menus import lock as panel_lock


def history(k):
    from g38_train import hashes

    return verified_run(k, OUT, PRE, STEPS, POLICIES, hashes())


def verified_run(k, out, parent, steps, policies, source):
    root = out / k
    protocol = json.loads((root / "protocol.json").read_text())
    initial = identity(parent)
    if protocol != {
        "arm": k,
        "start": initial,
        "source": source,
        "steps": steps,
    }:
        raise ValueError("bad initialization")
    logs = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    if len(logs) != steps or json.loads(
        (root / "complete.json").read_text()
    ) != identity(policies[k]):
        raise ValueError("unfinished")
    if identity(policies[k])["edges"] != initial["edges"]:
        raise ValueError("changed graph")
    for i, r in enumerate(logs):
        if (
            i + 1 != r["step"]
            or r["error"] > 5e-4
            or r["start"]["edges"] != initial["edges"]
        ):
            raise ValueError("replay error")
        if i % 16 == 0 and r["start"] != (
            identity(root / f"step{i}") if i else initial
        ):
            raise ValueError("wrong start")
        e = r["extra"]
        d = r["draft"]
        if (
            d["draws"] != 3 * r["options"]
            or d["menus"] != r["sweeps"]
            or d["options"] != r["options"]
            or r["alpha"] != weight("course" if assisted(k) else "joint", i + 1)
            or r["temp"] != temperature(k, i + 1)
            or r["pair_stats"].get("menus", 0) != r["sweeps"]
            or (not ranking(k) and r["pair_loss"] != 0)
            or e.get("attempts", 0) != 4 * (e.get("elite", 0) + e.get("boss", 0))
            or e.get("withheld_branches", 0) != 3 * e.get("withheld_options", 0)
            or r["combat"].get("signal", 0) != r["combat"].get("clear_switch", 0)
        ):
            raise ValueError("branch or selection mismatch")
        if not 0 <= e.get("withheld_turn_caps", 0) <= e.get("withheld_branches", 0):
            raise ValueError("incomplete censor audit")
        if not all(
            e.get(t + "_recovered", 0) <= e.get(t + "_mixed", 0) <= e.get(t, 0)
            for t in ("elite", "boss")
        ):
            raise ValueError("invalid practice counts")
        if abs(3 * r["winning_options"] - d.get("wins", 0)) > 1e-6:
            raise ValueError("branch win accounting")
        if any(x["cap"] for x in r["cells"].values()):
            raise ValueError("capped training run")
    blocks = []
    for i in range(0, steps, 16):
        rows = logs[i : i + 16]
        stats = {
            key: sum(x[key] for x in rows)
            for key in (
                "steps",
                "informative",
                "distinct",
                "options",
                "sweeps",
                "seconds",
                "winning_options",
            )
        }
        stats["temp"] = sum(x["temp"] for x in rows) / len(rows)
        for tag in ("combat", "policy", "draft", "extra", "pair_stats"):
            stats[tag] = dict(sum((Counter(x[tag]) for x in rows), Counter()))
        stats["outcomes"] = {
            h: {
                key: sum(x["cells"][h][key] for x in rows)
                for key in rows[0]["cells"][h]
            }
            for h in HEROES
        }
        stats["maxkl"] = max(x["kl"] for x in rows)
        stats["alpha"] = sum(x["alpha"] for x in rows) / len(rows)
        stats["maxerr"] = max(x["error"] for x in rows)
        blocks.append(stats)
    return {"protocol": protocol, "blocks": blocks}


def save(suffix, o):
    Path("results/graph38" + suffix + ".json").write_text(encode(o) + "\n")


def cell(rows, vocab):
    if not any(r["cap"] for r in rows):
        return completed(rows, vocab)
    c = seq_cell(rows, vocab)
    c["means"].update({m: sum(r[m] for r in rows) / len(rows) for m in METRICS})
    c["settled"] = dict(sum((Counter(r["settled"]) for r in rows), Counter()))
    done = [r for r in rows if not r["cap"]]
    c["uncensored_n"] = len(done)
    c["uncensored_j"] = sum(r["complete_j"] for r in done) / len(done)
    c["possible_wins"] = [c["wins"], c["wins"] + c["capped"]]
    return c


def analyze(keys, pairs, retest=False):
    vocab = load_vocab()
    raw = {k: read(k, retest) for k in keys}
    for k, by_hero in raw.items():
        for h, records in by_hero.items():
            for r in records:
                if r["cap"] and encode(replay_limit((k, h, r["opening"]))) != encode(r):
                    raise ValueError("unverified prefix")
    out = {k: {h: cell(u[h], vocab) for h in HEROES} for k, u in raw.items()}
    paired = {
        l + "-" + r: {h: contrast(raw[l][h], raw[r][h], METRICS) for h in HEROES}
        for l, r in pairs
        if l != r
    }
    return out, paired


def changes():
    import torch

    from g26_model import SEED, Scratch
    from g27_graph import COEFS
    from g35_stage_audit import deltas, state
    from g35_strict import MODELS, validate

    validate("fresh")
    validate("victory")
    net = Scratch(seed=SEED)
    net.edges.requires_grad_(False)
    net.edges.copy_(torch.tensor(COEFS["strong"]))
    params = {k for k, p in net.named_parameters() if p.requires_grad}
    initial = net.state_dict()
    for folder in (
        MODELS["random"],
        MODELS["victory"],
        MODELS["victory"].parent / "step0",
    ):
        if any(v["changed"] for v in deltas(initial, state(folder), params).values()):
            raise ValueError("unmatched random weights")
    return {
        k: deltas(
            initial if k in ("pre", "root", "joy") else state(PRE), state(path), params
        )
        for k, path in POLICIES.items()
    }


def joint_credit(training):
    """Absolute upper bound on full-win signal. Zero means W could not matter."""
    prior = json.loads(Path("results/graph37.json").read_text())
    if prior["locks"]["joint"]["model"] != identity(PRE):
        raise ValueError("wrong starting point")
    out = prior["joint_credit"]
    blocks = training["joint"]["blocks"]
    natural = sum(v["won"] for b in blocks for v in b["outcomes"].values())
    branches = sum(b["draft"].get("wins", 0) for b in blocks)
    out["continued_joint"] = {
        "natural_runs": STEPS * 16,
        "priced_continuations": sum(b["draft"]["draws"] for b in blocks),
        "natural_victories": natural,
        "all_menu_victories": branches,
        "victory_can_contribute": bool(natural or branches),
        "updates": sum(b["steps"] for b in blocks),
    }
    return out


PAIRS = [
    ("joint", "win"),
    ("warm", "joint"),
    ("rank", "warm"),
    ("course", "joint"),
    ("blend", "course"),
    ("blend", "rank"),
    ("rank", "joint"),
    ("blend", "win"),
]


def main():
    import torch

    torch.set_num_threads(1)
    if set(TEST) & set(RETEST) or len(set(TEST + RETEST)) != 2000:
        raise ValueError("overlap")
    training = {k: history(k) for k in ARMS}
    first = [
        json.loads((OUT / k / "history.jsonl").read_text().splitlines()[0])["cells"]
        for k in ARMS
    ]
    for group in (("win", "joint", "course"), ("warm", "rank", "blend")):
        if any(first[ARMS.index(k)] != first[ARMS.index(group[0])] for k in group):
            raise ValueError("first draws differ within temperature")
    for step in (80, STEPS):
        z = json.loads(Path(f"results/graph38-fixed{step}.json").read_text())
        if (
            z["inputs"] != panel_lock()
            or z["step"] != step
            or z["models"]
            != {
                k: identity(PRE if k == "pre" else OUT / k / f"step{step}")
                for k in ("pre", *ARMS)
            }
        ):
            raise ValueError("wrong fixed menu test")
    diff = changes()
    locks = {k: lock(k) for k in POLICIES}
    same = locks["pre"] == locks["win"]
    cells, paired = analyze(POLICIES, PAIRS)
    if same and cells["win"] != cells["pre"]:
        raise ValueError("identical exports disagree")
    candidate = choose({k: cells[k] for k in ARMS})
    for k, y in cells.items():
        print(
            k,
            [
                (c["wins"], c["act1"], round(c["means"]["complete_j"], 4))
                for c in y.values()
            ],
            flush=True,
        )
    print("candidate", candidate, flush=True)
    extra, more = analyze(ARMS, PAIRS, True)
    data = {
        "n": len(TEST),
        "candidate": candidate,
        "chosen": candidate,
        "replication": extra,
        "replicated_pairs": more,
        "win_equal_pre": same,
        "training": training,
        "joint_credit": joint_credit(training),
        "locks": locks,
        "cells": cells,
        "paired": paired,
        "parameters": diff,
    }
    save("", data)
    save(
        "-sources", {k: origins(k, data, reader=read, policies=POLICIES) for k in ARMS}
    )


if __name__ == "__main__":
    main()
