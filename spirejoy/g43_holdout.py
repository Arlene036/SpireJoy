"""Confirm tower swaps on the 800 openings per hero outside the exploratory subset."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g28_eval import contrast
from g41_graph import changed
from g43_eval import lock, read
from g43_swaps import FIELDS, OUT, PAIRS, POLICIES, check, run
from v8_collect import digest


def confirm(label, n):
    a, b = PAIRS[label]
    meta = [lock(a), lock(b), digest(Path(__file__)), digest(Path("g43_swaps.py"))]
    games = read(a)
    treatment = read(b)
    result = {"meta": meta}
    with ThreadPoolExecutor(n) as pool:
        for h in HEROES:
            ref = [r for i, r in enumerate(games[h]) if i % 5 != 1]
            alt = [r for i, r in enumerate(treatment[h]) if i % 5 != 1]
            if len(ref) != 800 or len(alt) != len(ref):
                raise ValueError("unexpected extra openings")
            edges = POLICIES[a] / "edges.json"
            for x in ref[::160]:
                check(run((a, a, a, h, x["opening"], edges)), x)
            section = result[h] = {"n": len(ref), "all": contrast(alt, ref, FIELDS)}
            for name, parts in (
                ("draft", (b, a, a)),
                ("other_build", (a, b, a)),
                ("combat", (a, a, b)),
            ):
                cache = OUT / f"holdout-{label}-{h}-{name}.json"
                if not cache.exists():
                    rows = list(
                        pool.map(run, [(*parts, h, x["opening"], edges) for x in ref])
                    )
                    info = {
                        "delta": contrast(rows, ref, FIELDS),
                        "caps": sum(r["cap"] for r in rows),
                    }
                    if name == "draft":
                        info["changed"] = sum(
                            changed(x["picks"], y["picks"])
                            for x, y in zip(rows, ref, strict=True)
                        )
                    cache.write_text(encode([meta, info]))
                header, report = json.loads(cache.read_text())
                if header != meta:
                    raise ValueError("changed actor")
                section[name] = report
                print(h, name, report["delta"]["floor"], flush=True)
    if meta[:2] != [lock(a), lock(b)]:
        raise ValueError("input changed")
    Path(f"results/graph43-check-{label}.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    confirm(sys.argv[1], int(sys.argv[2]))
