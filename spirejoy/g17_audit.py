"""Post-hoc coverage at the exact decision where a proposed card can be played."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g11_eval import wait_for
from g17_collect import DATA, ROLES, TRAIN, read, write
from g17_data import LABELS, split_rows
from kg_report import load_vocab
from v9_data import decode


def offered(row, vid):
    # Match a card option, not a potion, target selector or discard choice.
    if not row["is_combat"] or row["dtype"] != 1 or row["n_classes"] <= 1:
        return []
    return [
        i
        for i, (pos, kind) in enumerate(
            zip(row["cls_tok"], row["cls_kind"], strict=True)
        )
        if kind in (1, 2) and row["cat"][pos, 17] == vid
    ]


def inspect(hero):
    vocab = load_vocab()
    stats = defaultdict(Counter)
    total = Counter()
    for seed in TRAIN:
        f = DATA / f"{hero}-{seed}.gz"
        target = LABELS / (f.stem + ".json")
        wait_for(target)
        labels = json.loads(target.read_text())
        g, *lines = read(f)
        menus = {p[-1]: p for p in g["picks"]}
        for _, _, opts, a, i in menus.values():
            for vid in {v for kind, v in opts if kind == 17}:
                name = vocab[vid][1].removesuffix("_CARD")
                stats[name].update(
                    natural=1,
                    chosen=int(opts[a] == [17, vid]),
                    fork=int(str(i) in labels["roots"]),
                )
        for b, rows in split_rows(lines, decode(f.with_suffix(".bin"))):
            i, _, _r, a, _ = b["fork"]
            kind, vid = menus[i][2][a]
            if kind != 17:
                total["skip_or_other"] += 1
                continue
            name = vocab[vid][1].removesuffix("_CARD")
            y = np.array(labels["roots"][str(i)])[:, a, :]
            active = bool(y[0, 2] != y[1, 2])
            fights = list(b["bosses"].values())
            appeared = 0
            for boss in fights:
                start, n = boss["original"]
                appeared += int(
                    any(
                        e[0] == "play"
                        and start <= e[1] < start + n
                        and e[2].removesuffix("_CARD") == name
                        for _, (_, _, _, e) in boss["events"]
                    )
                )
            seen = taken = 0
            for row in rows:
                opts = offered(row, vid)
                seen += bool(opts)
                taken += row["a"] in opts
            counts = Counter(
                trials=1,
                wins=int(b["won"]),
                boss_play=int(appeared > 0),
                win_both=int(b["won"] and appeared == 2),
                with_opportunity=int(bool(seen)),
                decisions=seen,
                plays=taken,
                informative=int(active),
                with_signal=int(active and seen > 0),
                plays_with_signal=int(active) * taken,
            )
            total.update(counts)
            stats[name].update(counts)
    total.update(
        names=len(stats),
        fork_names=sum(c["fork"] > 0 for c in stats.values()),
        practiced_names=sum(c["with_signal"] > 0 for c in stats.values()),
    )
    return {"total": total, "cards": stats}


if __name__ == "__main__":
    table = {h: inspect(h) for h in ROLES}
    write(Path("results/graph17-exposure.json"), table)
    print({k: v["total"] for k, v in table.items()})
