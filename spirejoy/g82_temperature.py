"""Post-hoc battle temperature sensitivity at identical historical handoffs."""

import json
import sys
from pathlib import Path

from g26_eval import HEROES, encode
from g65_panel import paired
from g82_exam import HOLD, collect
from g82_play import BASE, stamp
from v8_collect import digest

PAIRS = (("sharpen", "strict"), ("cold", "full"))


def compare(x, y):
    fields = ("hero", "opening", "act", "position", "start")
    if not x or any(
        any(a[t] != b[t] for t in fields) for a, b in zip(x, y, strict=True)
    ):
        raise ValueError("not paired")
    out = {"n": len(x)}
    for k in ("direct", "target", "both", "two_j", "direct_j", "arrive", "caps"):
        out[k] = {
            "low": sum(a[k] for a in x),
            "default": sum(a[k] for a in y),
            "delta": paired([a[k] - b[k] for a, b in zip(x, y, strict=True)]),
        }
    return out


def main(workers):
    panel = Path("results/graph82-exam.json")
    old = json.loads(panel.read_text())
    if old["exam"] != digest(HOLD) or old["code"] != digest(Path("g82_exam.py")):
        raise ValueError("panel changed")
    starts = json.loads(HOLD.read_text())
    result = {
        "code": digest(Path(__file__)),
        "panel": digest(panel),
        "actors": {},
        "logs": {},
        "results": {},
    }
    for low, default in PAIRS:
        for k in (default, low):
            result["actors"][k] = stamp(k)
        if (
            stamp(low)["source"] != stamp(default)["source"]
            or stamp(default) != old["actors"][default]
        ):
            raise ValueError("different network")
        x, y = (collect(k, workers, starts) for k in (low, default))
        for k in (default, low):
            result["logs"][k] = digest(BASE / (k + ".exam"))
        if result["logs"][default] != old["logs"][default]:
            raise ValueError("unmatched control")
        data = result["results"][low] = {"combined": compare(x, y)}
        for h in HEROES:
            for a in (1, 2):
                data[f"{h}/{a}"] = compare(
                    *(
                        [r for r in g if r["hero"] == h and r["act"] == a]
                        for g in (x, y)
                    )
                )
    Path("results/graph82-temperature.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
