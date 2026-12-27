"""Resolve the optional curriculum comparison from verified bank coverage."""

import json
from pathlib import Path

from g66_play import ARMS as AVAILABLE
from v8_collect import digest

DECLARATION = Path("results/graph66-curriculum.json")


def active():
    d = json.loads(DECLARATION.read_text())
    if d["bank"] != digest(Path("results/graph66-bank.json")):
        raise ValueError("training bank report changed")
    return {
        k: v
        for k, v in AVAILABLE.items()
        if k not in ("broad", "bwin") or any(d["changed"].values())
    }


def declare():
    from g26_eval import HEROES, encode
    from g62_schedule import stamp
    from g64_schedule import get
    from g65_schedule import schedule
    from g66_broad import broaden

    pools = get()
    orig = schedule(pools)
    plan, changes = broaden(pools)
    if (stamp(orig) != stamp(plan)) != any(changes.values()):
        raise ValueError("inconsistent plans")
    out = {
        "bank": digest(Path("results/graph66-bank.json")),
        "original": stamp(orig),
        "new": stamp(plan),
        "changed": changes,
        "before": {h: sorted(pools[h, "near"]) for h in HEROES},
    }
    DECLARATION.write_text(encode(out) + "\n")
    print(out)


if __name__ == "__main__":
    declare()
