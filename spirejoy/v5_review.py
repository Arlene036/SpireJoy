"""Local diagnostic viewer with actual reward decisions, distinct from blind review."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from metrics import measure
from v2_blind import deck, info, name
from v2_env import ROLES, load
from v2_signal import clean
from v4_audit import options
from v4_data import TEST
from v5_eval import ROOT
from v5_report import CARDS


def display(p, i):
    k = p["kinds"][i]
    if k == 18:
        return "跳过"
    if k != 17:
        return "其他操作"
    t = next(t for t in p["tokens"] if t[0] == p["indices"][i])
    return name(options(p)[i]) + ("+" if t[3] == 1 else "")


def case(d, j, idx):
    p = d["path"][j]
    a = p["selected"]
    key = clean(options(p)[idx])
    current = info(p)
    tail = d["trace"][p["seen"] :]
    plays = [r for r in tail if r[6] == "play" and r[4] and clean(r[4]) == key]
    return dict(
        current,
        act=p["act"],
        floor=p["floor"],
        size=len(p["deck"]),
        picked=a == idx,
        alternatives=[display(p, i) for i in range(len(p["kinds"]))],
        chosen=a,
        teacher=p["teacher"],
        next=[
            (q["floor"], display(q, q["selected"]))
            for q in d["path"][j + 1 :]
            if q["type"] == 10
        ],
        end=d["floor"],
        won=d["outcome"] == "won",
        hands=len({(r[0], r[2]) for r in tail if any(clean(k) == key for k in r[9])}),
        plays=len(plays),
        boss_plays=sum(r[1] == "boss" for r in plays),
        final=deck(d["deck"]),
        tags=measure(dict(d, char=d["role"]))["tags"],
    )


def render(n):
    panel = json.loads((ROOT / f"paired-{n}.json").read_text())
    with (ROOT / f"paired-{n}.csv").open() as f:
        data = {(r["role"], r["card"]): r for r in csv.DictReader(f)}
    out = {"n": n, "by_role": {}}
    for c in ROLES:
        records = {
            k: {"name": name(k), "rates": data[c, k], "cases": []} for k in CARDS[c]
        }
        counts = defaultdict(int)
        for s in TEST[:n]:
            d = load(ROOT / "paired" / panel["policy"] / f"{c}-{s}.gz")
            if (d["role"], d["seed"], d["policy"], d["agent"]) != (
                c,
                s,
                panel["policy"],
                panel["agent"],
            ):
                raise ValueError("Unmatched record")
            for j, p in enumerate(d["path"]):
                if p["type"] != 10:
                    continue
                opts = [k.removesuffix("_CARD") for k in options(p)]
                for k in records.keys() & set(opts):
                    a = p["selected"]
                    idx = a if opts[a] == k else opts.index(k)
                    group = (k, idx == a, p["act"])
                    if counts[group] < 4:
                        records[k]["cases"].append(case(d, j, idx))
                        counts[group] += 1
        out["by_role"][c] = list(records.values())
    raw = json.dumps(out, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    html = Path("v5_review.tpl").read_text().replace("__REPORT__", raw)
    (ROOT / "review.html").write_text(html)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=1000)
    args = cli.parse_args()
    render(args.count)
