"""Name-level evaluation audit only. No choice of training samples or rewards."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g11_eval import wait_for
from g15_collect import DATA, ROLES, TRAIN, read, select, write
from g15_margin import threshold
from g15_model import signal
from g16_collect import OUT
from g16_run import TEST, config
from kg_report import load_vocab


def short(v):
    return v.removesuffix("_CARD")


def training(role):
    # Identify the number of distinct starting menus, distinct from the
    # number of downstream repeats. Count at name level, even for duplicates.
    vocab = load_vocab()
    stats = defaultdict(Counter)
    for seed in TRAIN:
        f = DATA / f"{role}-{seed}.gz"
        g, *baseline = read(f)
        chosen = select(g, role, seed)
        trials = [b for b in baseline if b["fork"][2] < 2] + read(
            OUT / "graph" / f.name
        )
        for p, (_, held, _, raw, x, _) in zip(g["picks"], g["kg"], strict=True):
            idx = p[-1]
            names = defaultdict(list)
            for j, (kind, v) in enumerate(p[2]):
                if kind == 17:
                    names[short(vocab[v][1])].append(j)
            for name, options in names.items():
                c = stats[name]
                c.update(menus=1, sampled=int(p[3] in options))
                if idx not in chosen:
                    continue
                c.update(
                    roots=1,
                    held_already=int(name in map(short, held)),
                    supported=int(max(signal(np.array(x))[options]) > 0),
                )
                for b in trials:
                    i, _, rep, a, _ = b["fork"]
                    if i != idx or a not in options:
                        continue
                    bosses = list(b["bosses"].values())
                    seen = []
                    for fight in bosses:
                        start, n = fight["original"]
                        seen.append(
                            any(
                                e[0] == "play"
                                and start <= e[1] < start + n
                                and short(e[2]) == name
                                for _, (_, _, _, e) in fight["events"]
                            )
                        )
                    retained = any(short(u) == name for u, _ in b["deck"])
                    c.update(
                        trials=1,
                        ordinary=int(rep < 2),
                        wins=int(b["won"]),
                        last_deck=int(retained),
                        boss_logged=int(bool(bosses)),
                        played=int(any(seen)),
                        won_held=int(retained and b["won"]),
                        won_played=int(b["won"] and any(seen)),
                        won_played_both=int(b["won"] and len(seen) == 2 and all(seen)),
                    )
    return stats


def inference(role, key="guide"):
    if key == "aligned":
        from g16_matched import relation

        weight = relation()["lambda"]
    else:
        weight = config(key)["lambda"]
    return card_margins(role, OUT / "test" / key, TEST, weight)


def card_margins(role, folder, seeds, weight):
    targets = graph()["targets"]
    vocab = load_vocab()
    stats = defaultdict(Counter)
    gaps = defaultdict(list)
    for seed in seeds:
        src = folder / f"{role}-{seed}.gz"
        wait_for(src)
        (g,) = read(src)
        for p, (_, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
            idx = []
            names = defaultdict(list)
            for j, (kind, v) in enumerate(p[2]):
                if kind == 17:
                    names[short(vocab[v][1])].append(j)
                    if str(v) in targets:
                        idx.append(j)
            strength = signal(np.asarray(x))
            scores = np.array(z)[idx]
            power = strength[idx]
            before = np.argmax(raw)
            for name, options in names.items():
                c = stats[name]
                gaps[name].append(max(raw) - max(raw[j] for j in options))
                c.update(
                    offered=1,
                    raw_top=int(before in options),
                    taken=int(p[3] in options),
                    gained=int(p[3] in options and before not in options),
                    lost=int(p[3] not in options and before in options),
                )
                interest = [idx.index(j) for j in options if j in idx]
                if not interest:
                    c["unmapped"] += 1
                    continue
                linked = max(power[interest]) > 0
                c.update(
                    linked=int(linked),
                    max_support=int(linked and max(power[interest]) == max(power)),
                )
                if p[3] not in idx:
                    c["locked_out"] += 1
                else:
                    c["double_top"] += int(
                        int((scores + weight * power).argmax()) in interest
                    )
                    c["within_four"] += int(
                        any(
                            (t := threshold(scores, power, j)) is not None
                            and t <= 3 * weight
                            for j in interest
                        )
                    )
    for k, row in stats.items():
        row["median_deficit"] = float(np.median(gaps[k]))
        if row["raw_top"] + row["gained"] - row["lost"] != row["taken"]:
            raise ValueError("inconsistent local deletion")
    return stats


if __name__ == "__main__":
    if "--aligned" in sys.argv:
        output = {role: inference(role, "aligned") for role in ROLES}
        write(Path("results/graph16-aligned-cards.json"), output)
        sys.exit(0)
    for key, func in [("training", training), ("inference", inference)]:
        result = {h: func(h) for h in ROLES}
        write(Path(f"results/graph16-{key}-cards.json"), result)
        print(key, flush=True)
