"""Check which *later* decisions inherit already resolved outcomes from the trial advantage."""

from collections import Counter
from pathlib import Path

from g26_eval import HEROES, encode
from g126_collect import MARK
from g126_train import compile_data
from v8_collect import digest

OUT = Path("results/graph126-credit.json")


def report():
    raw, adv, stats = compile_data()
    out = {
        "code": {
            str(f): digest(f) for f in (Path(__file__), MARK, Path("g126_train.py"))
        },
        "groups": stats,
    }
    for h in HEROES:
        total = Counter()
        for k, rows in raw.items():
            if k[0] != h:
                continue
            for mode in ("combat", "draft", "other"):
                ns = [sum(tag == mode for tag, _ in r) for r in rows]
                if not sum(ns):
                    continue
                total.update(
                    {
                        mode + "_groups": 1,
                        mode + "_partial": int(min(ns) == 0),
                        mode + "_rows": sum(ns),
                    }
                )
                for n, (s, m) in zip(ns, adv[k], strict=True):
                    for name, v in (("S", s), ("joint", m)):
                        total.update(
                            {
                                mode + "_" + name + "_positive": n * int(v > 1e-9),
                                mode + "_" + name + "_zero": n * int(abs(v) <= 1e-9),
                                mode + "_" + name + "_negative": n * int(v < -1e-9),
                                mode + "_" + name + "_total": n * v,
                            }
                        )
        out[h] = total
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
