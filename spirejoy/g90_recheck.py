"""Post-test only. Replay the identical legal opportunities that motivated G90.

Recover every menu for the two previous failure cases. At the first such menu
of each battle, intervene on all actions, using the same continuation policy.
These are repeated contexts in a few runs, never IID labels or training inputs.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g56_policy import offset
from g85_boss import metrics
from g89_eval import file, read
from g89_play import settings as legacy
from g90_opportunities import prob
from g90_play import BASE, settings, stamp
from v8_collect import digest
from v9_data import decode

HERO = "Silent"
TARGETS = ("MASTER_PLANNER", "CORROSIVE_WAVE")
ACTORS = ("prior", "prior_long", "prior_soft", "prior_both")
ROOT = BASE / "recheck"
OLD = Path("results/graph89-opportunities.json")
REPS = 4


def effect(hit, p, outcomes):
    """Compare forcing the card, averaged across targets, with other legal actions."""
    other = p[~hit]
    a = outcomes[hit].mean(0)
    b = (other / other.sum()) @ outcomes[~hit]
    return {"play": a.tolist(), "rest": b.tolist(), "difference": (a - b).tolist()}


def branch(s, g, f, act, r, hit, path):
    j, n, a = r["index"], r["n_classes"], r["a"]
    c, e = settings("prior", HERO, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_FORK53="1,2", SPIRE_REPS53=str(REPS))
    c[5:7] = ["sweep", path, str(j)]
    b, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    if (
        b["trace54"] != g["trace54"]
        or [x["fork"] for x in arms]
        != [[j, act, u, i, n] for u in range(REPS) for i in range(n)]
        or any(arms[a][k] != g[k] for k in ("deck", "won", "floor", "bosses"))
        or any(
            x["practice"]
            or x["retry"]
            or x["restart62"]
            or any(x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f))
            for x in arms
        )
    ):
        raise ValueError("inconsistent branches")
    if any("cap" in x for x in arms):
        return {"censored": True}
    # Exclude the factual stream from reporting, even when another action wins.
    y = np.asarray([metrics(x, f) for x in arms[n:]]).reshape(REPS - 1, n, 6).mean(0)
    return {"branches": (REPS - 1) * n, **effect(hit, prob(r["logits"]), y)}


def examine(task):
    game, key, receipt = task
    s = game["opening"]
    ids = [i for i, (t, v) in vocab().items() if t == "card" and name(v) == key]
    start = min(
        j
        for _, _, offer, a, j in game["picks"]
        if offer[a][0] == 17 and offer[a][1] in ids
    )
    out = ROOT / f"{s}-{key}.json"
    if out.exists():
        saved = json.loads(out.read_text())
        if saved["receipt"] != receipt:
            raise ValueError("recheck inputs changed")
        return saved["menus"]
    c, e = settings("prior", HERO, s, False)
    e["SPIRE_TRAIL54"] = "1"
    with TemporaryDirectory() as d:
        p = Path(d) / "rows"
        c[5:7] = ["trace-cal", p]
        factual = execute(c, e).stdout
        old, oe = legacy("full", HERO, s, False)
        oe["SPIRE_TRAIL54"] = "1"
        old[5:7] = ["trace-cal", Path(d) / "compare"]
        if execute(old, oe).stdout != factual or p.read_bytes() != old[6].read_bytes():
            raise ValueError("failed exact replay of prior actor")
        g = json.loads(factual)
        if any(game[t] != g[t] for t in ("won", "floor", "picks")):
            raise ValueError("different run")
        probes = {x[0]: x for x in g["probes51"]}
        menus = []
        seen = set()
        for r in decode(p):
            j = r["index"]
            if j <= start or r["dtype"] != 1 or r["n_classes"] < 2:
                continue
            hit = np.isin(r["cat"][r["cls_tok"], 17], ids) & np.isin(
                r["cls_kind"], (1, 2)
            )
            if not hit.any():
                continue
            _, f, turn, _, act, table, _, _ = probes[j]
            z = r["logits"]
            u = z - offset(table)
            search = {"prior": offset(table)}
            for actor in ACTORS[1:]:
                cmd, env = settings(actor, HERO, s, False)
                env.update(SPIRE_PREFIX62=encode(g["trace54"][:j]), SPIRE_TRAIL54="1")
                cmd[5:7] = ["trace-cal", Path(d) / "other"]
                other = json.loads(execute(cmd, env).stdout)
                item = next(decode(cmd[6]))
                test = other["probes51"][0]
                edge = offset(test[5])
                if (
                    other["restart62"] != j
                    or item["index"] != j
                    or test[:5] != probes[j][:5]
                    or other["trace54"][:j] != g["trace54"][:j]
                    or not np.allclose(item["logits"] - edge, u, atol=5e-6, rtol=0)
                    or any(
                        not np.array_equal(item[t], r[t])
                        for t in r
                        if t not in ("a", "logits", "logp", "value")
                    )
                ):
                    raise ValueError("different legal menu")
                search[actor] = edge
            np.savez_compressed(ROOT / f"{s}-{key}-{j}.npz", **r, hit=hit, **search)
            m = {
                "turn": turn,
                "index": j,
                "actual": int(hit[r["a"]]),
                "n": r["n_classes"],
                "mass": {
                    k: float(prob(u + v)[hit].sum())
                    for k, v in dict(search, raw=0).items()
                },
                "digest": digest(ROOT / f"{s}-{key}-{j}.npz"),
            }
            if f not in seen:
                seen.add(f)
                m["experiment"] = branch(s, g, f, act, r, hit, Path(d) / "fork")
            menus.append(m)
    out.write_text(encode({"receipt": receipt, "menus": menus}))
    print(key, s, len(menus), len(seen), flush=True)
    return menus


def collect(n):
    ROOT.mkdir(exist_ok=True, parents=True)
    receipt = {
        "code": digest(Path(__file__)),
        "games": digest(file("full")),
        "against": digest(OLD),
        "policies": {k: stamp(k) for k in ACTORS},
    }
    records = read("full")[HERO]
    jobs = [(r, key, receipt) for key in TARGETS for r in records if key in r["usage"]]
    with ThreadPoolExecutor(n) as pool:
        result = list(pool.map(examine, jobs))
    out = {}
    for key in TARGETS:
        games = [(r, v) for (r, k, _), v in zip(jobs, result, strict=True) if k == key]
        m = [x for _, g in games for x in g]
        ref = json.loads(OLD.read_text())["heroes"][HERO][key]
        if (
            len(m) != ref["menus"]
            or sum(x["actual"] for x in m) != ref["chosen"]
            or abs(sum(x["mass"]["prior"] for x in m) - ref["assisted_mass"]) > 1e-5
        ):
            raise ValueError("not the previously reported menus")
        ex = [x["experiment"] for x in m if "experiment" in x]
        valid = [x for x in ex if "branches" in x]
        out[key] = {
            "runs": len(games),
            "n": len(m),
            "battles": len(ex),
            "valid": len(valid),
            "branches": sum(x["branches"] for x in valid),
            "mass": {
                k: float(np.mean([x["mass"][k] for x in m])) for k in (*ACTORS, "raw")
            },
            "effects": {
                k: np.mean([x[k] for x in valid], 0).tolist()
                for k in ("play", "rest", "difference")
            }
            if valid
            else {},
            "indices": [
                (r["opening"], x["index"], x["digest"]) for r, g in games for x in g
            ],
        }
    (BASE / "recheck.json").write_text(encode({"receipt": receipt, "cards": out}))
    for k, v in out.items():
        print(k, {t: q for t, q in v.items() if t != "indices"})


if __name__ == "__main__":
    collect(int(sys.argv[1]))
