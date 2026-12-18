"""Local-only branch explorer. Present every held stream and its terminal receipts."""

import json
from pathlib import Path

import chord_extend as extra
import junction_collect as base
from joyrm.reuse import ReuseRewardModel
from judge_cards import describe
from junction_data import load
from recur_trial import ROOT
from relay_cache import paths
from switch_review import display_menu
from v9_collect import ROLES, digest, read
from v9_data import decode


def snapshot(m):
    from v8_model import N

    role, start = m["key"].split("-")
    files, _ = paths("binary", role, int(start))
    if digest(files[0]) != m["factual"]:
        raise ValueError("changed fork origin")
    (log,) = read(files[0])
    (pick,) = [p for p in log["picks"] if p[-1] == m["idx"]]
    row = next(r for r in decode(files[1]) if r["index"] == m["idx"])
    deck, relics, options = display_menu(row, N.C)
    if (
        m["n"] != 4
        or len(options) != 4
        or list(row["cls_kind"]) != [17, 17, 17, 18]
        or pick[0] != m["act"]
    ):
        raise ValueError("unrecognized menu")
    return {
        "opening": int(start),
        "floor": pick[1],
        "act": pick[0],
        "cards": list(deck.items()),
        "size": deck.total(),
        "relics": relics,
        "offers": options,
    }


def generate():
    model = ReuseRewardModel()
    data = {r: [] for r in ROLES}
    more = extra.more(load(), held=True)
    for m in load(check=True):
        key = m["key"]
        role = key.split("-")[0]
        menu = snapshot(m)
        sources = [(base.OUT, base.TRAIN_REPS, 0)]
        if key in more:
            sources.append((extra.OUT, extra.EXTRA, base.TRIALS))
        outcomes = iter(m["outcomes"] + more.get(key, []))
        for folder, skip, offset in sources:
            _, *games = read(folder / (key + ".gz"))
            if len(games) % 4:
                raise ValueError("incomplete menu")
            for i in range(skip, len(games) // 4):
                expected = next(outcomes)
                options = []
                for j, g in enumerate(games[4 * i : 4 * i + 4]):
                    if (
                        g["fork"] != [m["idx"], m["act"], i + offset, j, 4]
                        or expected[j][0] != g["won"]
                    ):
                        raise ValueError("mismatched continuation")
                    options.append(describe(g, model))
                data[role].append(({**menu, "stream": i + offset}, options))
        if next(outcomes, None) is not None:
            raise ValueError("missing continuation")
    return render(data)


def render(data, *, root=ROOT, count=54, expected_wins=251, roots=72):
    counts = [len(v) for v in data.values()]
    wins = sum(int(g["won"]) for v in data.values() for _, group in v for g in group)
    if counts != [count, count] or wins != expected_wins:
        raise ValueError("unexpected sample")
    labels = {"a": "第 1 张", "b": "第 2 张", "c": "第 3 张", "skip": "跳过"}
    payload = {
        "version": 3,
        "primary": "a",
        "labels": labels,
        "ids": list(range(1, count + 1)),
        "roots": roots,
        "menus": {r: [m for m, _ in rows] for r, rows in data.items()},
        "games": {
            k: {r: [g[i] for _, g in rows] for r, rows in data.items()}
            for i, k in enumerate(labels)
        },
    }
    template = Path("judge_cards.html").read_text()
    encoded = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (root / "forks.html").write_text(template.replace("{{payload}}", encoded))


if __name__ == "__main__":
    generate()
