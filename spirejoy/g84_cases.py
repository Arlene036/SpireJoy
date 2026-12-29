"""Read-only outcome checks for the user's example mechanics after all training."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g27_graph import COEFS
from g53_screen import execute
from g54_choices import events_after
from g55_bank import offset
from g57_context import GRAPH, SUPPORT
from g70_panel import distribution
from g84_eval import file, read, settings
from v8_collect import digest


def main(actor="full"):
    if actor not in ("strict", "full"):
        raise ValueError(actor)
    suffix = "-strict" if actor == "strict" else ""
    vocab = load_vocab()
    roles = json.loads(GRAPH.read_text())["roles"]
    out = {
        "source": digest(file(actor)),
        "graph": digest(GRAPH),
        "code": digest(Path(__file__)),
        "examples": [],
        "contexts": {},
    }
    cohort = json.loads(Path("results/graph15.json").read_text())["community"]
    for h, rs in read(actor).items():
        for r in rs:
            for (act, floor, offer, idx, j), (at, cards, _, z, x, q) in zip(
                r["picks"], r["context57"], strict=True
            ):
                mask = np.array([k == 17 for k, _ in offer])
                bias = np.asarray(x) @ COEFS["strong"]
                on = distribution(np.array(z), bias, mask, 0.35)
                off = distribution(np.array(z), bias * 0, mask, 0.35)
                if j != at or not np.allclose(
                    np.exp(q - np.max(q)) / np.exp(q - np.max(q)).sum(),
                    on,
                    atol=5e-6,
                    rtol=0,
                ):
                    raise ValueError("misaligned action")
                names = [
                    vocab[cid][1].removesuffix("_CARD") if k == 17 else None
                    for k, cid in offer
                ]
                for key in sorted(set(names).intersection(SUPPORT, cohort[h])):

                    def present(role, cards=cards):
                        return sum(
                            c.removesuffix("_CARD") in roles[role] for c in cards
                        )

                    n = present(SUPPORT[key])
                    take = names[idx] == key
                    grouped = out["contexts"].setdefault(key, {})
                    group = grouped.setdefault(
                        "three_plus" if n >= 3 else "other", Counter()
                    )
                    hit = np.array([c == key for c in names])
                    group.update(
                        n=1,
                        picks=int(take),
                        on=float(on[hit].sum()),
                        off=float(off[hit].sum()),
                    )
                    if key != "MASTER_PLANNER" or not take:
                        continue
                    cmd, env = settings(actor, h, r["opening"], False)
                    env["SPIRE_TRAIL54"] = "1"
                    g = json.loads(execute(cmd, env).stdout)
                    if any(g[t] != r[t] for t in ("won", "floor", "picks")):
                        raise ValueError("replay failed")
                    events = Counter()
                    limit = offset(g, j, False)
                    for battle_index, b in g["bosses"].items():
                        # Restrict to fights after the reward.
                        if int(battle_index) < limit:
                            continue
                        events.update(fights=1)
                        row = events_after(b, key)
                        if row is not None:
                            events.update(played_fights=1)
                            events.update(row)
                    out["examples"].append(
                        {
                            "act": act,
                            "floor": floor,
                            "size": len(cards),
                            "discard_sources": n,
                            "draw_sources": present("draw"),
                            "ending": r["floor"],
                            "events": events,
                        }
                    )
    Path(f"results/graph84{suffix}-cases.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
