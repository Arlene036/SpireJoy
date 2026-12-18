"""Report natural sampling versus menu branches. No inputs to fitting."""

import json
from collections import Counter
from pathlib import Path

from axis_rollout import OPENINGS
from chord_extend import schedule
from effect_rules import load_vocab
from junction_data import load
from relay_cache import paths
from v9_collect import ROLES, read


def exposure():
    menus = load()
    roots = {r["key"]: r["idx"] for r in menus}
    extra = schedule(menus)
    vocab = load_vocab()
    public = json.loads(Path("results/delta.json").read_text())["roles"]
    out = {}
    for role in ROLES:
        offered, taken, scheduled, repeated = (Counter() for _ in range(4))
        seen = set()
        for s in OPENINGS:
            key = f"{role}-{s}"
            trace = paths("binary", role, s)[0][0]
            (g,) = read(trace)
            for _, _, options, decision, index in g["picks"]:
                if len(options) < 2:
                    continue
                ids = {
                    vocab[x][1].removesuffix("_CARD")
                    for kind, x in options
                    if kind == 17
                }
                offered.update(ids)
                kind, ident = options[decision]
                if kind == 17:
                    taken.update([vocab[ident][1].removesuffix("_CARD")])
                if index == roots.get(key):
                    scheduled.update(ids)
                    if key in extra:
                        repeated.update(ids)
                    seen.add(key)
        if seen != {k for k in roots if k.startswith(role + "-")}:
            raise ValueError("missing screen")
        out[role] = {
            "distinct_offered": len(offered),
            "distinct_selected": len(taken),
            "distinct_forked": len(scheduled),
            "distinct_expanded": len(repeated),
            "counts": {
                name: [offered[name], taken[name], scheduled[name], repeated[name]]
                for name in public[role]["community"]
            },
        }
    return out


if __name__ == "__main__":
    print(json.dumps(exposure(), allow_nan=False))
