"""Read-only delayed payoff ledger for the forced-play side of the fixed panel."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g29_usage import name
from g53_screen import execute
from g54_choices import events_after
from g57_context import GRAPH, SUPPORT
from g81_settlement import observe
from g85_boss import metrics
from g89_eval import read
from g90_play import BASE, settings, stamp
from g90_recheck import HERO, REPS, ROOT
from v8_collect import digest


def recheck(task):
    card, s, j, checksum, m, record = task
    snap = ROOT / f"{s}-{card}-{j}.npz"
    if digest(snap) != checksum:
        raise ValueError("snapshot changed")
    with np.load(snap, allow_pickle=False) as z:
        hit = z["hit"]
    n = len(hit)
    cmd, env = settings("prior", HERO, s, False)
    env.update(SPIRE_FORK53="1,2", SPIRE_REPS53=str(REPS), SPIRE_TRAIL54="1")
    with TemporaryDirectory() as d:
        cmd[5:7] = ["sweep", Path(d) / "sweep", str(j)]
        g, *branches = map(json.loads, execute(cmd, env).stdout.splitlines())
    _, f, _, _, act, *_ = next(x for x in g["probes51"] if x[0] == j)
    if any(g[k] != record[k] for k in ("won", "floor", "picks")) or [
        x["fork"] for x in branches
    ] != [[j, act, u, i, n] for u in range(REPS) for i in range(n)]:
        raise ValueError("different fork")
    rows = [x for i, x in enumerate(branches[n:]) if hit[i % n]]
    if not np.allclose(
        np.mean([metrics(a, f) for a in rows], 0),
        m["experiment"]["play"],
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError("different outcomes")
    k = max(i for i, menu in enumerate(g["picks"]) if menu[-1] < j)
    position, cards, *_ = record["context57"][k]
    if position != g["picks"][k][-1]:
        raise ValueError("wrong build context")
    roles = json.loads(GRAPH.read_text())["roles"][SUPPORT[card]]
    evidence = Counter()
    for x in rows:
        battle = x["bosses"][str(f)]
        info = events_after(battle, card)
        if info is None:
            raise ValueError("play not logged")
        t = observe(battle)[card]
        evidence.update(info)
        evidence.update(
            trials=1,
            clears=int(battle["cleared"]),
            discarding=int(info["discard_events"] > 0),
            activation=int(info["proven_mark"] > 0),
            direct_settlement=int(t["ticks"] > 0),
            direct_damage=t["damage"],
            upstream_settlement=int(t["linked_ticks"] > 0),
            upstream_damage=t["linked_damage"],
        )
    return card, {
        "last_offer_size": len(cards),
        "last_offer_support": sum(name(c) in roles for c in cards),
        "earliest_turn": m["turn"],
        "observed": evidence,
        "clear_delta": m["experiment"]["difference"][0],
    }


def main(workers):
    pending = []
    source = BASE / "recheck.json"
    panel = json.loads(source.read_text())
    facts = {r["opening"]: r for r in read("full")[HERO]}
    for key, cohort in panel["cards"].items():
        for s, j, checksum in cohort["indices"]:
            doc = json.loads((ROOT / f"{s}-{key}.json").read_text())
            m = next(m for m in doc["menus"] if m["index"] == j)
            if "branches" in m.get("experiment", {}):
                pending.append((key, s, j, checksum, m, facts[s]))
    result = {
        "source": digest(Path(__file__)),
        "records": digest(source),
        "graph": digest(GRAPH),
        "model": stamp("prior"),
        "cards": {},
    }
    with ThreadPoolExecutor(workers) as pool:
        for key, row in pool.map(recheck, pending):
            cell = result["cards"].setdefault(key, {"total": Counter(), "fights": []})
            cell["total"].update(row["observed"])
            cell["fights"].append(row)
    for key, v in result["cards"].items():
        if len(v["fights"]) != panel["cards"][key]["valid"]:
            raise ValueError("missing interventions")
        print(key, v["total"])
    Path("results/graph90-links.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
