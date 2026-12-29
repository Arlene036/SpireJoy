"""Verify actual plays after taking a card. Isolate name matches from identity and payout."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import numpy as np

from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g53_screen import execute
from g56_policy import offset
from g81_settlement import observe
from g85_proof import cycle
from g88_chain import effects
from g91_eval import file, read
from g91_play import settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import evaluate, window
from v8_collect import digest
from v9_data import decode
from v9_score import raw


def prob(scores):
    z = np.exp(scores.astype(float) - scores.max())
    return z / z.sum()


def loops(b):
    """Use active burns and post-boundary direct paid plays of the original instance."""
    out = cycle(b)
    if not out["has_active"]:
        return out
    seq, plays = timeline(b)
    first, n = b["original"]
    orig = range(first, first + n)
    burn = [
        (i, a[1])
        for p in plays.values()
        for i, a in p.events["burn"]
        if a[1] != p.uid and a[1] in orig
    ]
    zone = [
        (j, sum(map(len, z[:3])))
        for j, _, z in b["zones"]
        if not z[3] and any(i < j and uid in z[4] for i, uid in burn)
    ]
    valid = {
        node
        for i, node, v in raw(b, window(b, True), True)["ledger"]
        if v > 0 and seq[i][1][3][0] == "hit"
    }
    for size in (8, 12, None):
        start = next((j for j, s in zone if size is None or s <= size), None)
        if start is None:
            continue
        prefix = "paid_" + str(size or "any") + "_"
        flags = set()
        prev = {}
        drawn = {}
        names = set()
        for i, (t, _, _, e) in seq:
            if i < start:
                continue
            if e[0] == "draw":
                drawn[e[1]] = i
            p = plays.get(i)
            if i not in valid or not p or p.auto:
                continue
            if (t, p.key) in names:
                flags.add("name")
            names.add((t, p.key))
            if p.uid not in orig:
                continue
            if p.uid in prev:
                last, end = prev[p.uid]
                if 0 <= end < i:
                    fresh = drawn.get(p.uid, -1) > end
                    flags.add("again")
                    if fresh:
                        flags.add("redrawn")
                    if t == last:
                        flags.add("instance")
                        flags.add("with_draw" if fresh else "no_draw_record")
            prev[p.uid] = (t, p.end)
        out.update(prefix + x for x in flags)
    return out


def choices(g, p, indices, keys):
    tables = {x[0]: x[5] for x in g["probes51"]}
    stats = defaultdict(Counter)
    for r in decode(p):
        j = r["index"]
        if r["dtype"] != 1 or r["n_classes"] < 2:
            continue
        ids = r["cat"][r["cls_tok"], 17]
        cards = np.array([keys.get(int(t), "") for t in ids])
        z = r["logits"]
        u = z - offset(tables[j])
        for k in set(cards) & indices.keys():
            if j <= indices[k]:
                continue
            hit = (cards == k) & np.isin(r["cls_kind"], (1, 2))
            if hit.any():
                stats[k].update(
                    menus=1,
                    chosen=int(hit[r["a"]]),
                    raw_top=int(hit[u.argmax()]),
                    assisted_top=int(hit[z.argmax()]),
                    raw_mass=float(prob(u)[hit].sum()),
                    assisted_mass=float(prob(z)[hit].sum()),
                )
    return dict(stats)


def one(job):
    k, r, keys = job
    h = r["hero"]
    c, e = settings(k, h, r["opening"], False)
    with TemporaryDirectory() as d:
        p = Path(d) / "trace"
        c[5:7] = ["trace-cal", p]
        g = json.loads(execute(c, e).stdout)
        if (
            any(g[t] != r[t] for t in ("picks", "floor", "won"))
            or abs(evaluate(g, full=True)["joy"] - r["complete_j"]) > 1e-8
        ):
            raise ValueError("unstable replay")
        first = {}
        indices = {}
        for (_, _, offer, a, j), b in zip(g["picks"], g["completed"], strict=True):
            kind, num = offer[a]
            if kind == 17 and num in keys:
                first.setdefault(keys[num], b)
                indices.setdefault(keys[num], j)
        selected = choices(g, p, indices, keys) if indices else {}
    obs = {
        t: Counter(runs=1, later=int(f < len(g["bosses"]))) for t, f in first.items()
    }
    bosses, chain = Counter(), Counter()
    for j in range(len(g["bosses"])):
        b = g["bosses"][str(j)]
        if h == "Ironclad" and b["room"] == "boss":
            bosses.update(loops(b))
        if h == "Silent":
            chain.update(effects(b))
        if any(f <= j for f in first.values()):
            played = observe(b)
            for key in obs.keys() & played.keys():
                if first[key] <= j:
                    obs[key].update(played[key])
    for t, x in obs.items():
        for metric, tag in (
            ("played", "play"),
            ("repeat", "repeat"),
            ("direct8", "contributed"),
        ):
            if bool(x[metric]) != (tag in r["usage"][t]):
                raise ValueError("usage changed")
        x.update(
            used=int(x["played"] > 0),
            repeated=int(x["repeat"] > 0),
            triggered=int(x["marked"] + x["generated"] > 0),
        )
        x.update(selected.get(t, {}))
    return h, obs, bosses, chain


def main(k, n):
    src = Path("results/graph15.json")
    panel = json.loads(src.read_text())["community"]
    games = read(k)
    ids = {
        h: {
            i: name(t)
            for i, (kind, t) in vocab().items()
            if kind == "card" and name(t) in panel[h]
        }
        for h in HEROES
    }
    records = {h: {key: Counter() for key in panel[h]} for h in HEROES}
    bosses, chain = Counter(), Counter()
    jobs = [(k, r, ids[h]) for h in HEROES for r in games[h]]
    with ProcessPoolExecutor(n) as pool:
        for i, (h, rec, b, x) in enumerate(pool.map(one, jobs), 1):
            for t, item in rec.items():
                records[h][t].update(item)
            bosses.update(b)
            chain.update(x)
            if i % 250 == 0:
                print(k, i, flush=True)
    result = {
        "source": digest(Path(__file__)),
        "panel": digest(src),
        "data": digest(file(k)),
        "actor": stamp(k),
        "heroes": records,
        "bosses": bosses,
        "refunds": chain,
    }
    Path(f"results/graph91-{k}-receipts.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
