"""At a held draft, cross the draft distribution with the subsequent combat actor.

The entire prefix and all later build weights stay fixed. Unlike comparing two
natural runs this can separate a change in execution from a change in the draw
of reward cards. The continuation can still visit another route or encounter.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g119_bank import context
from g119_entries import load
from g120_bank import FIELDS, REPS, decisions, encounter, outcome, rows
from g120_play import ARMS, BASE, folder, settings, stamp
from v8_collect import digest
from v9_data import decode

OUT = Path("results/graph120-intervention.json")
LOG = BASE / "counterfactual.json"
KEYS = (
    "clear",
    "local",
    "stage",
    "won",
    "return",
    "J",
    "links",
    "reuse",
    "flow",
    "peak",
)


def alternate(task):
    r, t = task
    h, s = t["hero"], t["opening"]
    c, e = settings("parent", h, s, False)
    alt = settings("combat_only", h, s, False)[0][2]
    e.update(
        SPIRE_STREAM="120010000",
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(t["cut"]),
        SPIRE_REPS53=str(REPS + 1),
        SPIRE_FORK53="10",
    )
    j, i, n = r["index"], r["encounter120"], r["n_classes"]
    with TemporaryDirectory() as d:
        p = Path(d) / "fork"
        c[5:7] = ["sweep", p, str(j)]
        c.extend(["--after", c[1], alt, c[-1]])
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        current = next(x for x in decode(p) if x["index"] == j)
    sig = encounter(g, i)
    if (
        g["trace54"][: len(t["cut"])] != t["cut"]
        or g["restart62"] != len(t["cut"])
        or g["practice"]
        or g["retry"]
        or (10, j, i) not in decisions(g, t)
        or sig != (2, r["floor120"], r["room120"], r["enemy120"])
        or any(not np.array_equal(a, r[k]) for k, a in current.items())
        or not np.allclose(context(g, current)[1], r["prob"], atol=1e-7)
        or [x["fork"] for x in arms]
        != [[j, 2, u, a, n] for u in range(REPS + 1) for a in range(n)]
        or any(x["retry"] or x["practice"] or x["restart62"] for x in arms)
        or any(
            x["bosses"][str(k)] != g["bosses"][str(k)] for x in arms for k in range(i)
        )
    ):
        raise ValueError(("menu not replayed", h, s))
    record = {"hero": h, "opening": s, "cap": any("cap" in x for x in arms)}
    if not record["cap"]:
        record["outcomes"] = (
            np.array([outcome(x, i, j, sig) for x in arms[n:]])
            .reshape(REPS, n, len(FIELDS))
            .tolist()
        )
    return record


def crossed(p, q, a, b):
    """Conditional means, paired differences and interaction by opening."""
    n = len(p)
    if (
        q.shape != p.shape
        or a.shape != b.shape
        or a.shape != (REPS, n, len(FIELDS))
        or not all(np.isfinite(y).all() for y in (a, b, p, q))
        or not all(np.isclose(y.sum(), 1) and y.min() >= 0 for y in (p, q))
    ):
        raise ValueError("mismatched arms")
    out = {
        "matched": min(v[:, :, FIELDS.index("matched")].min() for v in (a, b)),
        "switch": int(p.argmax() != q.argmax()),
        "tv": abs(p - q).sum() / 2,
    }
    for k in KEYS:
        i = FIELDS.index(k)
        x, y = a[:, :, i], b[:, :, i]
        full = x.mean(0) @ p
        draft = x.mean(0) @ q
        combat = y.mean(0) @ p
        both = y.mean(0) @ q
        values = {
            "baseline": full,
            "draft": draft - full,
            "combat": combat - full,
            "both": both - full,
            "interaction": both - draft - combat + full,
        }
        if k == "clear":
            values["rescue"] = ((y > x).mean(0)) @ p
            values["lost"] = ((y < x).mean(0)) @ p
            values["max_gap"] = np.ptp(x.mean(0))

            # Select from the old actor's clears in two streams. Split ties.
            def lift(t, x=x):
                v = np.delete(x, t, axis=0).sum(0)
                return x[t, v == v.max()].mean() - x[t] @ p

            values["held_gap"] = np.mean([lift(t) for t in range(REPS)])
        out.update({f"{k}/{name}": v for name, v in values.items()})
    return out


def graph_test(kind, raw, standard, boost, a, b):
    """Post-hoc. Change one draft menu, then use a common continuation policy."""
    skip = kind != 17
    if not all(np.allclose(p[skip], standard[skip], atol=2e-6) for p in (raw, boost)):
        raise ValueError("graph changed skip")
    out = {}
    for k in ("clear", "local", "stage", "return", "J"):
        x, y = (d[:, :, FIELDS.index(k)].mean(0) for d in (a, b))
        for name, diff in (("graph", standard - raw), ("boost", boost - standard)):
            out[f"{k}/{name}_old"] = diff @ x
            out[f"{k}/{name}_new"] = diff @ y
            out[f"{k}/{name}_interaction"] = diff @ (y - x)
    return out


def source():
    return {
        "bank": digest(BASE / "hold/complete.json"),
        "code": digest(Path(__file__)),
        "weights": {k: stamp(k)["source"] for k in ("parent", "joint", "combat_only")},
    }


def tasks():
    bank = {(r["hero"], r["opening"]): r for r in load("hold")}
    return [
        (r, bank[r["hero"], r["opening"]]) for r in rows("hold") if r["dtype"] == 10
    ]


def report():
    import torch

    from g76_train import read_net
    from g120_train import replay

    d = json.loads(LOG.read_text())
    if d["source"] != source():
        raise ValueError("changed interventions")
    data = [r for r, _ in tasks()]

    def variant(k):
        net = read_net(folder(ARMS[k]))
        with torch.no_grad():
            net.edges.mul_(ARMS[k].graph)
        return replay(net, data)[0]

    probs, off, boost = (variant(k) for k in ("joint", "off", "boost"))
    groups = {h: [] for h in HEROES}
    caps = {h: 0 for h in HEROES}
    for r, p, u, v, z in zip(data, probs, off, boost, d["arms"], strict=True):
        h = r["hero"]
        if (h, r["opening"]) != (z["hero"], z["opening"]):
            raise ValueError("changed ordering")
        if z["cap"]:
            caps[h] += 1
            continue
        a, b = r["results"], np.asarray(z["outcomes"])
        metrics = crossed(r["prob"].astype(float), p, a, b)
        metrics.update(graph_test(r["cls_kind"], u, p, v, a, b))
        groups[h].append((r["room120"], metrics))
    out = {"source": d["source"], "records": digest(LOG), "caps": caps, "groups": {}}
    for h, items in groups.items():
        for room in ("all", "matched", "boss", "elite", "monster"):
            subset = [
                v
                for kind, v in items
                if room == "all" or (v["matched"] and room in ("matched", kind))
            ]
            out["groups"][h + "/" + room] = {
                "menus": len(subset),
                "estimates": {k: paired([v[k] for v in subset]) for k in subset[0]}
                if subset
                else {},
            }
    return out


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    before = source()
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        records = []
        for z in pool.map(alternate, tasks()):
            records.append(z)
            if len(records) % 16 == 0:
                print(len(records), flush=True)
    if before != source():
        raise ValueError("actors changed")
    LOG.write_text(encode({"source": before, "arms": records}))
    OUT.write_text(encode(report()) + "\n")
