"""Inspect both suffix policies for the exact same choices, with all games visible."""

import argparse
from pathlib import Path

from accord_fit import training
from accord_flow import support
from accord_trial import DEV, POLICIES, ROOT, actors
from cascade_review import generate
from switch_review import display_menu
from v9_collect import ROLES, read


def mark(boss):
    turns = []
    support(boss, turns_out=turns)
    return turns


def columns(base, pooled):
    names = []
    streams = []
    for label, y in (
        [("A", base)]
        if len(pooled) == len(base)
        else [("A", base), ("B", pooled[len(base) :]), ("合并", pooled)]
    ):
        w = y[:, :, 0]
        for objective, score in [
            ("纯胜负", w),
            ("规则回报", 0.2 * w + 0.8 * y[:, :, 2]),
        ]:
            names.append(label + " · " + objective)
            streams.append(
                [
                    [int(x), len(y), round(float(z), 4)]
                    for x, z in zip(w.sum(0), score.mean(0), strict=True)
                ]
            )
    return names, streams


def menus(report, data=None, *, label="accord"):
    from v8_model import N

    keys, base, pooled, _, info = training() if data is None else data
    if info != report["training"][label]["training"]:
        raise ValueError("unexpected training archive")
    data = {k: [] for k in ROLES}
    for (p, i), (role, act, _, row, grid, opts), m in zip(
        keys, base, pooled, strict=True
    ):
        deck, relics, offers = display_menu(row, N.C)
        if len(offers) != len(opts):
            raise ValueError("wrong option count")
        (floor,) = [f for _, f, _, _, idx in read(p)[0]["picks"] if i == idx]
        names, streams = columns(grid, m[4])
        data[role].append(
            {
                "seed": int(p.stem.split("-")[1]),
                "act": act,
                "floor": floor,
                "offers": offers,
                "relics": relics,
                "cards": list(deck.items()),
                "size": deck.total(),
                "streams": streams,
                "names": names,
            }
        )
    return {
        k: sorted(rows, key=lambda m: (-len(m["streams"]), m["seed"], m["floor"]))
        for k, rows in data.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--report", type=Path, default=Path("results/accord.json"))
    generate(
        cli.parse_args().report,
        root=ROOT,
        labels=POLICIES,
        starts=DEV,
        actor_fn=actors,
        arm="accord",
        menu_fn=menus,
        mark=mark,
    )
