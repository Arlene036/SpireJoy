"""Complete list of pairs with strict, repeated reversal. Inspection after fitting only."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from g15_model import signal
from g18_collect import OUT, ROLES, TRAIN, digest, read, write
from g18_data import manifest, receipt
from switch_review import display_menu
from v9_data import decode


def stable_pairs(old, new):
    if old.shape != new.shape or len(old) != 2:
        raise ValueError("not two paired streams")
    for i, j in combinations(range(old.shape[1]), 2):
        d = old[:, i] - old[:, j]
        e = new[:, i] - new[:, j]
        if min(d) > 1e-8 and max(e) < -1e-8:
            yield i, j
        if max(d) < -1e-8 and min(e) > 1e-8:
            yield j, i


def main():
    from v8_model import N

    records = {}
    for k in ("stale", "guide"):
        if manifest(k) != json.loads(receipt(k).read_text())["inputs"]:
            raise ValueError("label mismatch")
        records[k] = json.loads((OUT / k / "labels.json").read_text())
    totals = json.loads(Path("results/graph18-audit.json").read_text())
    rows = []
    for h in ROLES:
        for s in TRAIN:
            tag = f"{h}-{s}"
            src = OUT / "guide" / (tag + ".gz")
            for idx in records["guide"][tag]["roots"]:
                pay = {k: np.array(q[tag]["roots"][idx]) for k, q in records.items()}
                pairs = list(stable_pairs(*(p[:, :, 2] for p in pay.values())))
                if not pairs:
                    continue
                verified = records["guide"][tag]["files"]
                if [digest(src), digest(src.with_suffix(".bin"))] != verified[:2]:
                    raise ValueError("wrong menu")
                g = read(src)[0]
                ((p, x),) = [
                    (p, x)
                    for p, x in zip(g["picks"], g["kg"], strict=True)
                    if p[-1] == int(idx)
                ]
                (menu,) = [
                    q for q in decode(src.with_suffix(".bin")) if q["index"] == int(idx)
                ]
                deck, relics, offers = display_menu(menu, N.C)
                if (
                    sum(deck.values()) != len(x[1])
                    or x[0] != p[-1]
                    or len(offers) != len(p[2])
                ):
                    raise ValueError("misaligned state")
                rows.append(
                    {
                        "hero": h,
                        "seed": s,
                        "menu": int(idx),
                        "act": p[0],
                        "floor": p[1],
                        "deck": deck,
                        "relics": relics,
                        "offers": offers,
                        "base": x[3],
                        "support": signal(np.array(x[4])).tolist(),
                        "pairs": pairs,
                        "reward": {k: v[:, :, 2].tolist() for k, v in pay.items()},
                    }
                )
        if (
            sum(len(r["pairs"]) for r in rows if r["hero"] == h)
            != totals["change"][h]["counts"]["repeated_flip"]
        ):
            raise ValueError("missing reversal")
    write(OUT / "flips.json", rows)
    for r in rows:
        print(
            r["hero"],
            r["seed"],
            r["floor"],
            sum(r["deck"].values()),
            r["offers"],
            r["pairs"],
            [round(u, 3) for u in r["support"]],
        )


if __name__ == "__main__":
    main()
