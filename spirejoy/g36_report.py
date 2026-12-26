"""Seed-paired summaries of held-out games, with provenance and action checks."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g34_sources import inspect as origins
from g35_report import cell as previous
from g36_design import ARMS, OUT, PRE, RETEST, STEPS, TEST
from g36_eval import METRICS, POLICIES, lock, read, run
from g36_events import EVENTS
from g36_menus import lock as panel_lock


def history(k):
    from g36_train import hashes

    record = verified_run(k, OUT, PRE, STEPS, POLICIES, hashes())
    path = OUT / k / "recovery.json"
    if path.exists():
        from v8_collect import digest

        audit = json.loads(path.read_text())
        if audit["source"] != digest(Path("g36_recover.py")) or any(
            r["options"] * 3 != r["branches"] or not 0 < r["turn_caps"] < r["branches"]
            for r in audit["withheld"]
        ):
            raise ValueError("unverified censoring")
        record["recovery"] = audit
    return record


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
        d = r["draft"]
        if (
            d["draws"] != 3 * r["options"]
            or d["menus"] != r["sweeps"]
            or d["options"] != r["options"]
            or d["used_draws"] != (3 if k in ("repeat", "list") else 1) * r["options"]
            or r["n_targets"] != (d.get("variable", 0) if k == "list" else 0)
            or (r["projection"] > 0) != (r["n_targets"] > 0)
            or r["combat"].get("signal", 0) != r["combat"].get("clear_switch", 0)
        ):
            raise ValueError("branch or selection mismatch")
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
                "n_targets",
                "winning_options",
            )
        }
        for tag in ("combat", "policy", "draft"):
            stats[tag] = dict(sum((Counter(x[tag]) for x in rows), Counter()))
        stats["outcomes"] = {
            h: {
                key: sum(x["cells"][h][key] for x in rows)
                for key in rows[0]["cells"][h]
            }
            for h in HEROES
        }
        stats["maxkl"] = max(x["kl"] for x in rows)
        stats["aux_average"] = sum(x["projection"] for x in rows) / len(rows)
        stats["maxerr"] = max(x["error"] for x in rows)
        blocks.append(stats)
    return {"protocol": protocol, "blocks": blocks}


def cell(rows, vocab):
    c = previous(rows, vocab)
    c["means"].update({k: sum(r[k] for r in rows) / len(rows) for k in EVENTS})
    return c


def save(suffix, o):
    Path("results/graph36" + suffix + ".json").write_text(encode(o) + "\n")


def analyze(keys, pairs, retest=False):
    vocab = load_vocab()
    raw = {k: read(k, retest) for k in keys}
    out = {k: {h: cell(u[h], vocab) for h in HEROES} for k, u in raw.items()}
    paired = {
        l + "-" + r: {h: contrast(raw[l][h], raw[r][h], METRICS) for h in HEROES}
        for l, r in pairs
        if l != r
    }
    return out, paired


def choose(cells):
    def rank(k):
        cs = list(cells[k].values())
        return (
            sum(c["wins"] for c in cs),
            sum(c["act1"] for c in cs),
            sum(c["means"]["complete_j"] for c in cs),
        )

    return max(cells, key=rank)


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
        k: deltas(initial if k == "pre" else state(PRE), state(path), params)
        for k, path in POLICIES.items()
    }


def main(workers):
    import torch

    torch.set_num_threads(1)
    if set(TEST) & set(RETEST) or len(set(TEST + RETEST)) != 2000:
        raise ValueError("overlap")
    training = {k: history(k) for k in ARMS}
    first = [
        json.loads((OUT / k / "history.jsonl").read_text().splitlines()[0])["cells"]
        for k in ARMS
    ]
    if not all(d == first[0] for d in first):
        raise ValueError("first draws differ")
    for step in (32, STEPS):
        z = json.loads(Path(f"results/graph36-fixed{step}.json").read_text())
        if (
            z["inputs"] != panel_lock()
            or z["step"] != step
            or z["models"]
            != {
                k: identity(PRE if k == "pre" else OUT / k / f"step{step}")
                for k in POLICIES
            }
        ):
            raise ValueError("wrong fixed menu test")
    diff = changes()
    locks = {k: lock(k) for k in POLICIES}
    same = locks["pre"] == locks["win"]
    cells, paired = analyze(
        POLICIES,
        [
            *zip(ARMS[2:], ARMS[1:-1], strict=True),
            *((k, "win") for k in ARMS[1:]),
            ("repeat", "joint"),
            ("list", "joint"),
        ],
    )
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
    confirm = list(ARMS)
    for k in confirm:
        run(k, workers, True)
    extra, more = analyze(
        confirm,
        [
            *zip(ARMS[2:], ARMS[1:-1], strict=True),
            *((k, "win") for k in ARMS[1:]),
            ("repeat", "joint"),
            ("list", "joint"),
        ],
        True,
    )
    data = {
        "n": len(TEST),
        "candidate": candidate,
        "chosen": candidate,
        "replication": extra,
        "replicated_pairs": more,
        "win_equal_pre": same,
        "training": training,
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
    import sys

    main(int(sys.argv[1]))
