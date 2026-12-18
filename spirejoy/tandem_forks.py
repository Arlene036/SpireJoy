"""Local explorer for all matched, unused continuations at the 160 training menus."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import canopy_data
import junction_data
import tandem_data
from pulse_reward import Pulse
from recur_examples import snapshot
from relay_cache import paths
from replica_probe import scores
from rise_replay import jobs
from tandem_alignment import held
from tandem_collect import OUT, ROOT
from tandem_eval import actors
from tandem_report import viewer
from v9_collect import ROLES, read
from v9_data import decode


def records():
    for _, path, n in jobs():
        if n:
            yield from read(path)[n + 1 :]
    for m in tandem_data.load():
        yield from read(OUT / (m["key"] + ".gz"))[13:]


def main(
    root=ROOT,
    version=6,
    current="tandem",
    get_actors=actors,
    make_view=viewer,
    game_stream=held,
    project=None,
):
    import torch

    from v8_model import read_policy

    torch.set_num_threads(1)
    view = make_view()
    models = {k: read_policy(get_actors(k)[-1])[0].eval() for k in ("binary", current)}
    menus = {}
    states = []
    for m in [*junction_data.load(), *canopy_data.load(), *tandem_data.load()]:
        key = m["key"], m["idx"]
        menus[key] = snapshot(m)
        hero, seed = m["key"].split("-")
        files, _ = paths("binary", hero, int(seed))
        states.append(next(r for r in decode(files[1]) if r["index"] == m["idx"]))
    for label, net in models.items():
        for menu, z in zip(menus.values(), scores(net, states), strict=True):
            menu[label] = int(np.argmax(z))
    logs = defaultdict(list)
    proxy = {h: Pulse(h) for h in ROLES}
    for (key, g), raw in zip(game_stream(), records(), strict=True):
        h = key[0].split("-")[0]
        i, act, t, a, n = raw["fork"]
        if (
            (i, act, n) != (key[1], menus[key]["act"], 4)
            or raw["deck"] != g["deck"]
            or raw["won"] != g["won"]
        ):
            raise ValueError("held observation mismatch")
        items = logs[h, key, t]
        if a != len(items):
            raise ValueError("out of order")
        r = view(dict(g, floor=raw["floor"]))
        r["pulse"] = proxy[h].target(project(g) if project else g)
        r["high"] = g["won"] and r["pulse"] >= proxy[h].reference["cut"]
        items.append(r)
    sets = {h: [] for h in ROLES}
    for (h, k, t), items in logs.items():
        if len(items) != 4:
            raise ValueError("missing option")
        sets[h].append((dict(menus[k], stream=t), items))
    if len(menus) != 160 or any(len(a) != 98 for a in sets.values()):
        raise ValueError("unexpected menu count")
    labels = {"a": "第 1 张", "b": "第 2 张", "c": "第 3 张", "skip": "跳过"}
    export = {
        "version": version,
        "primary": "a",
        "labels": labels,
        "roots": 160,
        "ids": list(range(98)),
        "menus": {h: [m for m, _ in a] for h, a in sets.items()},
        "games": {
            k: {h: [v[i] for _, v in a] for h, a in sets.items()}
            for i, k in enumerate(labels)
        },
    }
    body = json.dumps(
        export, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (root / "forks.html").write_text(
        Path("judge_cards.html").read_text().replace("{{payload}}", body)
    )
    print(len(logs), "groups")


if __name__ == "__main__":
    main()
