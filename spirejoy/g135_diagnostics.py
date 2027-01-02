"""Paired menu diagnostics. A match never changes rewards or action ranks."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g135_play as play
import g135_train as train
from g26_eval import HEROES, encode
from g76_train import read_net
from g120_fit import conflict
from g128_train import logits, unpack
from g134_diagnostics import aggregate, switched, tv
from v8_collect import digest

PAIRS = (
    ("first", "random"),
    ("focus", "wide"),
    ("focus", "first"),
    ("first", "guard"),
    ("focus", "guard"),
)


@torch.no_grad()
def predict(nets, roots):
    for combat in (True, False):
        rows = [r for r in train.row_groups(roots) if (r["role"] == "combat") == combat]
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            args, _, mask = unpack([t["case"] for t in batch])
            for k, net in nets.items():
                factors = (1, 0, 4) if not combat and k == "first" else (1, 0)
                for f in factors:
                    z = logits(net, *args[:-1], args[-1] * f, combat)
                    y = z.double().masked_fill(mask, -1e7).softmax(1).numpy()
                    for t, p in zip(batch, y, strict=True):
                        t.setdefault("dist", {})[k if f == 1 else k + str(f)] = p[
                            : len(t["p"])
                        ]
            for t in batch:
                d = t["dist"]
                if not np.allclose(d["guard"], t["p"], atol=2e-5, rtol=0):
                    raise ValueError("unmatched distribution")
                if not combat:
                    take = t["case"][2].eq(17).numpy()
                    if not all(np.array_equal(d[k], d["first"]) for k in play.NEW):
                        raise ValueError("draft paths differ")
                    if not all(
                        np.allclose(
                            d["first"][~take],
                            d["first" + str(i)][~take],
                            rtol=0,
                            atol=4e-6,
                        )
                        for i in (0, 4)
                    ):
                        raise ValueError("graph changed non-card probability")


def metrics(t):
    d = t["dist"]
    p = d["guard"]
    q = t["q"].mean(0)
    m = t.get("matching", [])
    v = {"range": float(np.ptp(q)), "flat": int(np.ptp(q) < 1e-8)}
    for k in play.NAMES:
        u = d[k]
        v[k + "/match"] = float(u[m].sum())
        v[k + "/top"] = int(u.argmax() in m)
        v[k + "/sharp"] = int(u.max() >= 0.995)
        v[k + "/rare"] = float(np.maximum(u - p, 0)[p < 0.001].sum())
    for a, b in PAIRS:
        prefix = a + "-" + b + "/"
        v[prefix + "value"] = float(q @ (d[a] - d[b]))
        v[prefix + "raw"] = float(q @ (d[a + "0"] - d[b + "0"]))
        v[prefix + "switch"] = switched(d[a], d[b])
        v[prefix + "tv"] = tv(d[a], d[b])
        v[prefix + "match"] = float((d[a] - d[b])[m].sum())
    for k in ("small", "wide"):
        y = t[k].numpy()
        v[k + "/requested"] = float(np.maximum(y - p, 0)[p < 0.001].sum())
        v[k + "/label_tv"] = tv(y, p)
    if t["role"] == "draft":
        for a, b in (("first", "first0"), ("first4", "first")):
            v[a + "-" + b + "/move"] = switched(d[a], d[b])
            v[a + "-" + b + "/value"] = float(q @ (d[a] - d[b]))
    return v


def conditional(t):
    """Separate ranking and evaluation draws when grouping by usefulness.

    Compare playing the card now against other actions. Compare the expected
    value of the two policies separately. No implicit obligation to play it.
    """
    m = np.zeros(len(t["p"]), dtype=bool)
    m[t["matching"]] = True
    if not m.any() or m.all():
        return
    halves = t["q"].reshape(2, 2, -1).mean(1)
    gap = halves[:, m].mean(1) - halves[:, ~m].mean(1)
    for i in (0, 1):
        if abs(gap[i]) < 1e-8:
            continue
        q = halves[1 - i]
        record = {"same": gap[i], "other": gap[1 - i]}
        for a, b in PAIRS[:2]:
            delta = t["dist"][a] - t["dist"][b]
            record[a + "/delta"] = float(delta[m].sum())
            record[a + "/value"] = float(delta @ q)
        yield ("positive" if gap[i] > 0 else "negative"), record


def diagnostic(roots):
    tables = defaultdict(list)
    coverage = defaultdict(Counter)
    for root in roots:
        _, h, s = root["job"]
        t = root["draft"]
        d = t["dist"]
        tables[h, "draft"].append((s, metrics(t)))
        v = conflict(
            t["case"][2].eq(17).numpy(),
            d["guard"],
            d["first"],
            d["guard0"],
            d["first0"],
            t["q"].mean(0),
        )
        if v:
            tables[h, "active"].append((s, v))
        for b in root["branches"]:
            random = train.selected(b, "random")
            first = train.selected(b, "first")
            coverage[h].update(
                branches=1,
                using_two=int(random is not first),
                reachable=int(b["reachable"]),
            )
            if b["reachable"]:
                a = metrics(first)
                tables[h, "playable"].append((s, a))
                if first is not random:
                    tables[h, "different"].append((s, a))
                for tag, z in conditional(first):
                    tables[h, tag].append((s, z))
            tables[h, "uniform"].append((s, metrics(random)))
    return {
        h: {
            tag: aggregate(sample)
            for (name, tag), sample in tables.items()
            if h == name
        }
        for h in HEROES
    }, coverage


def census(index):
    """Audit training exposure after locking all checkpoints."""
    from g29_usage import name, vocab

    ids = vocab()
    counts = defaultdict(lambda: defaultdict(Counter))
    for job, sha in zip(train.bank.jobs(), index["hashes"], strict=True):
        if job[0] != "train":
            continue
        p = train.bank.path(job)
        if digest(p) != sha:
            raise ValueError("stale exposure record")
        for b in train.bank.read(p)["branches"]:
            if b["uid"] is None:
                continue
            key = name(ids[b["uid"]][1])
            c = counts[job[1]][key]
            c.update(offers=1)
            if b["menus"]:
                c.update(
                    random=int(bool(b["menus"][0]["matching"])),
                    first=int(bool(b["menus"][-1]["matching"])),
                )
    return counts


def main():
    torch.set_num_threads(1)
    source = train.seal()
    bank = json.loads(train.bank.INDEX.read_text())
    if source["hashes"] != bank["hashes"][: len(source["hashes"])]:
        raise ValueError("different cohort")
    log = json.loads(train.OUT.read_text())
    if log["inputs"] != train.origin():
        raise ValueError("changed model")
    nets = {
        k: read_net(play.folder(play.ARMS[k])).requires_grad_(False) for k in play.NAMES
    }
    roots, errors = train.load("hold", nets["guard"])
    train.label(roots, log["scale"])
    predict(nets, roots)
    results, counts = diagnostic(roots)
    paths = (
        train.bank.INDEX,
        train.OUT,
        "g135_diagnostics.py",
        "g134_diagnostics.py",
        "g65_panel.py",
        "g120_fit.py",
        "g29_usage.py",
    )
    data = {
        "actors": {k: play.stamp(k) for k in play.NAMES},
        "source": {str(p): digest(Path(p)) for p in paths},
        "errors": errors,
        "results": results,
        "counts": counts,
        "bank": bank["counts"],
        "coverage": census(bank),
    }
    Path("results/graph135-diagnostics.json").write_text(encode(data) + "\n")
    for h in HEROES:
        print(h, counts[h], results[h]["playable"]["stats"]["first-random/value"])


if __name__ == "__main__":
    main()
