"""Paired suffix ablation, option transfer and name-level audit. Read only after the fit plan."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g5_evidence import key as pair_name
from g5_evidence import neighbors, played
from g21_collect import OUT as PREV
from g21_collect import ROLES, TRAIN, digest, read, write
from g22_counter import highlights
from g22_data import SAMPLES
from g22_reward import SCORES, scores
from g22_signal import choose, cluster, paired
from g23_batches import blocks
from g23_data import RESULT, validate
from g23_sample import HYBRIDS, OUT
from kg_run import inputs
from pulse_reward import Pulse

CELLS = ("greedy", "build", "combat", "joint")
NAMES = ("W", "JoyRM17", "rank", "high")


def effects(v):
    g, b, c, j = (np.asarray(v[k]).mean(axis=0) for k in CELLS)
    return {
        "build_vs_greedy": b - g,
        "combat_vs_greedy": c - g,
        "both_vs_greedy": j - g,
        "interaction": j - b - c + g,
    }


def estimates(v):
    return {
        "build": v["build"],
        "combat": v["combat"],
        "joint2": v["joint"],
        "hybrid": blocks(v["build"], v["combat"]),
        "joint4": blocks(v["joint"], v["extra"]),
    }


def partners(g, name):
    """An act-one new name can later reappear in a different copy. No UID continuity claim."""
    links = neighbors()[name] - {name}
    option = inputs()["targets"]
    chosen = set()
    seen = False
    for p, y in zip(g["picks"], g["kg"], strict=True):
        if name not in y[1]:
            continue
        offered = [option.get(str(v)) if k == 17 else None for k, v in p[2]]
        seen |= bool(set(offered) & links)
        if offered[p[3]] in links:
            chosen.add(offered[p[3]])
    res = Counter(
        eligible=1, offered=int(seen), joined=int(bool(chosen)), wins=int(g["won"])
    )
    if not g["won"] or not chosen:
        return res
    res["won_joined"] = 1
    final = {k for k, _ in g["deck"]}
    if name not in final or not chosen & final:
        return res
    res["retained"] = 1
    pairs = {pair_name(name, c) for c in chosen & final}
    a, b = [played(f) for f in g["bosses"].values()]
    res.update(
        together=int(bool(pairs & (a[0] | b[0]))),
        transfer=int(bool(pairs & (a[1] | b[1]))),
        repeated=int(bool(pairs & a[1] & b[1])),
    )
    return res


def collect(hero, s, src, stats):
    tag = f"{hero}-{s}"
    file = tag + ".gz"
    pulse = Pulse(hero)
    parent, *old = read(PREV / "start" / file)
    check, *extra = read(SAMPLES / file)
    if check != parent:
        raise ValueError("unaligned control")
    lines = {"joint": old}
    for k in HYBRIDS:
        natural, *lines[k] = read(OUT / k / file)
        if natural != parent:
            raise ValueError("unaligned hybrid")
    scored = {}
    for k in ("joint", *HYBRIDS):
        source = src["joint"][tag] if k == "joint" else src[k][k + "/" + tag]
        result = {
            int(i): scores(
                y if k != "joint" else [*y, src["greedy"][tag][i]], src["ref"][hero]
            )
            for i, y in source.items()
        }
        trials = [*old, *extra] if k == "joint" else lines[k]
        high = highlights(trials, pulse, {i: y.shape[:2] for i, y in result.items()})
        scored[k] = {
            i: np.concatenate([y, high[i][..., None]], axis=2)
            for i, y in result.items()
        }
    menus = {
        p[-1]: (p, y[1]) for p, y in zip(parent["picks"], parent["kg"], strict=True)
    }
    for k, runs in {**lines, "greedy": extra}.items():
        for g in runs:
            i, act, r, a, _ = g["fork"]
            if (r != 9 if k == "greedy" else r not in (1, 2)) or act != 1:
                continue
            p, held = menus[i]
            kind, v = p[2][a]
            if kind != 17:
                continue
            name = inputs()["targets"].get(str(v))
            if name not in neighbors() or name in held or not neighbors()[name]:
                continue
            stats[k].update(partners(g, name))
    rows = []
    for i, v in scored["joint"].items():
        cells = {
            "greedy": v[8:9],
            "joint": v[:2],
            "extra": v[2:4],
            **{k: scored[k][i] for k in HYBRIDS},
        }
        rows.append(cells)
    if len(rows) != 2:
        raise ValueError("incomplete menus")
    return rows


def summarize(panel):
    flat = [m for opening in panel for m in opening]
    out = {}
    for k in CELLS:
        sampled = np.concatenate([x[k].reshape(-1, len(NAMES)) for x in flat])
        rows = [
            np.mean([x[k].mean(axis=(0, 1)) for x in opening], axis=0)
            for opening in panel
        ]
        out[k] = {
            "trials": len(sampled),
            "wins": int(sampled[:, 0].sum()),
            "high": int(sampled[:, 3].sum()),
            "balanced": cluster(rows),
        }
    out["contrasts"] = {
        k: cluster(
            [
                np.mean([effects(x)[k].mean(axis=0) for x in opening], axis=0)
                for opening in panel
            ]
        )
        for k in effects(flat[0])
    }
    out["greedy_menus"] = {
        "n": len(flat),
        "any_high": sum(int(x["greedy"][0, :, 3].max()) for x in flat),
        "all_high": sum(int(x["greedy"][0, :, 3].min()) for x in flat),
        "at_least_two_wins": sum(int(x["greedy"][0, :, 0].sum() >= 2) for x in flat),
        "win_high_and_win_ordinary": sum(
            int(len(set(x["greedy"][0, x["greedy"][0, :, 0] == 1, 3])) == 2)
            for x in flat
        ),
    }
    transfer = {}
    for method in estimates(flat[0]):
        rows = [[(estimates(x)[method], x["greedy"]) for x in op] for op in panel]
        vals = {
            name: np.stack(
                [np.mean([choose(a, b, c) for a, b in op], axis=0) for op in rows]
            )
            for c, name in ((0, "win"), (2, "rank"))
        }
        transfer[method] = {
            "common_win_sign": cluster(
                [sum(paired(a, b) for a, b in op) for op in rows], ratios=True
            ),
            **{k: cluster(v) for k, v in vals.items()},
            "rank_minus_win": cluster(vals["rank"][:, 2:] - vals["win"][:, 2:]),
        }
    for other in ("joint2", "joint4"):
        diff = []
        for op in panel:
            diff.append(
                np.mean(
                    [
                        choose(estimates(x)["hybrid"], x["greedy"], 2)[2:]
                        - choose(estimates(x)[other], x["greedy"], 2)[2:]
                        for x in op
                    ],
                    axis=0,
                )
            )
        transfer["hybrid_minus_" + other] = cluster(diff)
    out["transfer"] = transfer
    return out


def inputs_for_audit():
    mapping = json.loads((OUT / "returns.json").read_text())
    return {
        "joint": json.loads((SAMPLES / "train.json").read_text()),
        "greedy": json.loads((SAMPLES / "greedy.json").read_text()),
        "ref": json.loads(SCORES.read_text()),
        **dict.fromkeys(HYBRIDS, mapping),
    }


def main():
    validate()
    src = inputs_for_audit()
    output = {
        "inputs": digest(RESULT),
        "measure": list(NAMES),
        "transfer_columns": ["non_tie", "fit_delta", *NAMES],
    }
    for h in ROLES:
        stats = {k: Counter() for k in CELLS}
        panels = [collect(h, s, src, stats) for s in TRAIN]
        output[h] = {"root_follow": stats, **summarize(panels)}
        print(h, output[h]["greedy_menus"], flush=True)
    write(Path("results/graph23-cross.json"), output)


if __name__ == "__main__":
    main()
