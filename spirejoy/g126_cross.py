"""Post-hoc, cross-hero diagnostic. Trace active burns on Silent as well as Ironclad."""

import json
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g65_panel import paired
from g91_receipts import loops
from g126_play import ARMS, PAIRS, file, path, read
from v8_collect import digest

OUT = Path("results/graph126-cross.json")


def measure(job):
    k, h, s, key = job
    p = path(k, h, s)
    if digest(p) != key:
        raise ValueError("stale events")
    game = json.loads(zlib.decompress(p.read_bytes()))
    totals = Counter()
    for b in game["bosses"].values():
        z = loops(b)
        totals.update(
            fights=1,
            missing=z["unknown"],
            active=z["has_active"],
            burns=z["active"],
            paid=z["paid_any_redrawn"],
            eight=z["paid_8_redrawn"],
            multi=int(z["active"] >= 3),
            unknown_after=z["no_snapshot"],
        )
    for name in ("active", "paid", "eight", "multi"):
        totals[name + "_runs"] = int(totals[name] > 0)
    return totals


def main(n):
    out = {
        "code": {
            f: digest(Path(f))
            for f in ("g126_cross.py", "g91_receipts.py", "g85_proof.py", "g57_uid.py")
        },
        "files": {},
    }
    with ProcessPoolExecutor(n) as pool:
        data = {h: {} for h in HEROES}
        for k in ARMS:
            out["files"][k] = digest(file(k))
            for h, rows in read(k).items():
                data[h][k] = list(
                    pool.map(
                        measure,
                        [(k, h, r["opening"], r["event_hash"]) for r in rows],
                        chunksize=12,
                    )
                )
            print(k, flush=True)
    for h, d in data.items():
        out[h] = {
            "totals": {k: dict(sum(v, Counter())) for k, v in d.items()},
            "paired": {
                a + "-" + b: {
                    m: paired([x[m] - y[m] for x, y in zip(d[a], d[b], strict=True)])
                    for m in ("active_runs", "paid_runs", "eight_runs", "multi_runs")
                }
                for a, b in PAIRS
            },
        }
    OUT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
