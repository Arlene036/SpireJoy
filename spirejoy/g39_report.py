"""Seed-paired summaries of held-out games, with provenance and action checks."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g39_design import (
    ARMS,
    N_BOSS,
    OUT,
    PRE,
    RETEST,
    STEPS,
    TEST,
    TRIALS,
    weight,
)
from g39_eval import METRICS, POLICIES, lock, read
from g39_eval import replay as replay_limit
from g39_menus import lock as panel_lock


def history(k):
    from g39_train import hashes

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
    if k != "tokens" and identity(policies[k])["edges"] != initial["edges"]:
        raise ValueError("changed graph")
    for i, r in enumerate(logs):
        if (
            i + 1 != r["step"]
            or r["error"] > 5e-4
            or (k != "tokens" and r["start"]["edges"] != initial["edges"])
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
            or r["alpha"] != weight(k, i + 1)
            or r["drill"]["starts"] != 2 * N_BOSS
            or r["drill"]["attempts"] != 2 * N_BOSS * TRIALS
            or (k != "tokens" and r["norm"] != 0.0)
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
        stats["link_norm"] = rows[-1]["norm"]
        for tag in ("combat", "policy", "draft", "extra", "drill"):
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
    Path("results/graph39" + suffix + ".json").write_text(encode(o) + "\n")


def cell(rows, vocab):
    from g38_report import cell as prior

    c = prior(rows, vocab)
    c["means"]["guarded"] = sum(r["guarded"] for r in rows) / len(rows)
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
    data = {}
    for k, path in POLICIES.items():
        target = state(path)
        source = state(PRE) if k in ARMS else initial
        link = target.pop("link", None)
        data[k] = deltas(source, target, params)
        if k in ARMS:
            if (
                link is None
                or link.shape != (10, 32)
                or (k != "tokens" and link.count_nonzero())
            ):
                raise ValueError("graph changed")
            data[k]["context"] = {
                "total": link.numel(),
                "changed": int(link.count_nonzero()),
                "row_norms": link.norm(dim=1).tolist(),
            }
    return data


PAIRS = [
    ("strict", "root"),
    ("strict", "joy"),
    ("pre", "strict"),
    ("course", "win"),
    ("guard", "course"),
    ("boss", "guard"),
    ("tokens", "boss"),
    ("boss", "pre"),
    ("guard", "pre"),
    ("tokens", "pre"),
]


def select(cells):
    return max(
        ARMS,
        key=lambda k: (
            sum(c["act1"] for c in cells[k].values()),
            sum(c["means"]["guarded"] for c in cells[k].values()),
        ),
    )


def main():
    import torch

    from g39_bank import bank

    torch.set_num_threads(1)
    if set(TEST) & set(RETEST) or len(set(TEST + RETEST)) != 2000:
        raise ValueError("overlap")
    training = {k: history(k) for k in ARMS}
    starts = [
        json.loads((OUT / k / "history.jsonl").read_text().splitlines()[0])
        for k in ARMS
    ]
    ref = starts[0]
    for row in starts:
        if row["start"] != identity(PRE) or row["drill"] != ref["drill"]:
            raise ValueError("different initial samples")
        for h in HEROES:
            for name in ref["cells"][h]:
                if name != "joy" and ref["cells"][h][name] != row["cells"][h][name]:
                    raise ValueError("changed first trajectory")
    for step in (64, STEPS):
        z = json.loads(Path(f"results/graph39-fixed{step}.json").read_text())
        if (
            z["inputs"] != panel_lock()
            or z["step"] != step
            or z["models"]
            != {
                k: identity(PRE if k == "pre" else OUT / k / f"step{step}")
                for k in ("pre", *ARMS)
            }
        ):
            raise ValueError("wrong fixed menus")
    diff = changes()
    locks = {k: lock(k) for k in POLICIES}
    same = locks["pre"] == locks["win"]
    cells, paired = analyze(POLICIES, PAIRS)
    candidate = select(cells)
    print("primary", candidate, flush=True)
    extra, more = analyze(POLICIES, PAIRS, True)
    if same and any(d["pre"] != d["win"] for d in (cells, extra)):
        raise ValueError("conflicting evaluation")

    def total(k, col):
        return sum(v[col] for v in extra[k].values())

    chosen = (
        candidate
        if total(candidate, "act1") > total("pre", "act1")
        and total(candidate, "wins") >= total("pre", "wins")
        else "pre"
    )
    print("retained", chosen)
    save(
        "",
        {
            "n": len(TEST),
            "candidate": candidate,
            "chosen": chosen,
            "cells": cells,
            "paired": paired,
            "replication": extra,
            "replicated_pairs": more,
            "bank": {h: len(v) for h, v in bank().items()},
            "win_equal_pre": same,
            "locks": locks,
            "training": training,
            "parameters": diff,
        },
    )


if __name__ == "__main__":
    main()
