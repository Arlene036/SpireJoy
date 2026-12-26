"""Follow every Act 2 clearer of the token checkpoint through readout interventions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from g14_cycle import cycle
from g26_eval import STREAM, encode
from g39_eval import POLICIES, read
from g39_graph import graph
from g39_play import collect
from g39_report import save


def details(policy, h, r, check=False):
    x, g = collect(policy, h, r["opening"], STREAM)
    if check and (g["picks"] != r["picks"] or x["floor"] != r["floor"]):
        raise ValueError("inconsistent run")
    return {
        "floor": x["floor"],
        "acts": x["acts"],
        "won": x["won"],
        "size": len(g["deck"]),
        "menus": len(g["picks"]),
        "skips": sum(m[2][m[3]][0] == 18 for m in g["picks"]),
        "bosses": [
            {"act": v["act"], "won": v["cleared"], "stats": cycle(v)}
            for v in sorted(g["bosses"].values(), key=lambda a: a["act"])
            if v["room"] == "boss"
        ],
    }


def main():
    parent = POLICIES["tokens"]
    rows = []
    for rep in (False, True):
        for h, rs in read("tokens", rep).items():
            for r in rs:
                if not r["act2"]:
                    continue
                item = {
                    "panel": "replication" if rep else "primary",
                    "hero": h,
                    "full": details(parent, h, r, True),
                }
                with TemporaryDirectory() as temp:
                    base = Path(temp)
                    for f in ("build.e2ew", "combat.e2ew"):
                        (base / f).symlink_to((parent / f).resolve())
                    for mode in ("off", "direct", "heavy"):
                        obj = graph(
                            json.loads((parent / "edges.json").read_text()), mode
                        )
                        (base / "edges.json").write_text(encode(obj))
                        item[mode] = details(base, h, r)
                rows.append(item)
    save("-deep", rows)


if __name__ == "__main__":
    main()
