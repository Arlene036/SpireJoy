"""After fitting, can a draft sweep also supply later combat menus?

Use the same parent and training roots. Count all card actions, regardless
of the old policy. A name match is not a card-instance attribution.
"""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g134_bank as bank
from g26_eval import encode
from g29_usage import name, vocab
from g128_data import thaw
from v8_collect import digest
from v9_data import decode


def measure(rows, ids, key):
    offered = selected = 0
    first = 0
    for r in rows:
        if r["dtype"] != 1 or r["n_classes"] < 2:
            continue
        matching = [
            i
            for i, kind in enumerate(r["cls_kind"])
            if kind in (1, 2) and name(ids[r["cat"][r["cls_tok"][i], 17]][1]) == key
        ]
        if matching:
            chose = int(r["a"] in matching)
            if not offered:
                first = chose
            selected += chose
            offered += 1
    return Counter(
        offers=1,
        reachable=int(offered > 0),
        chose_first=first,
        chose_any=int(selected > 0),
        later_menus=offered,
    )


def sample(pair):
    job, sha = pair
    part, hero, s = job
    path = bank.path(job)
    if part != "train" or digest(path) != sha:
        raise ValueError("changed source")
    root = bank.read(path)
    r = thaw(root["menus"]["draft"]["row"])
    j, n = r["index"], r["n_classes"]
    cmd, env = bank.prev.settings("guard", hero, s, False)
    env.update(SPIRE_STREAM="134000000", SPIRE_TRAIL54="1")
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "original"
        cmd[5:7] = ["trace-cal", log]
        g = json.loads(bank.execute(cmd, env).stdout)
        original = [x for x in decode(log) if x["index"] > j and x["dtype"] == 1]
    before = bank.offset(g, j, False)
    picked = g["trace54"][j][1]
    if g["trace54"][j] != [10, picked, n] or bank.locate(g, s)["draft"] != j:
        raise ValueError("different draft")
    ids = vocab()
    offers = next(t[2] for t in g["picks"] if t[4] == j)
    result = defaultdict(Counter)
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "rows"
        cmd[5:7] = ["trace-cal", p]
        for a, (kind, uid) in enumerate(offers):
            if kind != 17:
                continue
            if r["cls_kind"][a] != kind or uid != r["cat"][r["cls_tok"][a], 17]:
                raise ValueError("unmatched card")
            cut = g["trace54"][:j] + [[10, a, n]]
            trial = json.loads(
                bank.execute(cmd, dict(env, SPIRE_PREFIX62=encode(cut))).stdout
            )
            if (
                trial["restart62"] != j + 1
                or trial["trace54"][: j + 1] != cut
                or trial["practice"]
                or trial["retry"]
                or "cap" in trial
            ):
                raise ValueError("invalid continuation")
            actual = int(a == picked)
            if any(
                trial["bosses"][str(i)] != g["bosses"][str(i)] for i in range(before)
            ):
                raise ValueError("original branch changed")
            key = name(ids[uid][1])
            c = measure(decode(p), ids, key)
            c.update(
                original=actual,
                natural=measure(original, ids, key)["reachable"] if actual else 0,
            )
            result[key].update(c)
    return hero, dict(result)


def cached(pair):
    (_, hero, s), sha = pair
    p = bank.BASE / "reach" / f"{hero}-{s}.json"
    stamp = [sha, digest(Path(__file__))]
    if not p.exists():
        value = sample(pair)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(encode([stamp, value]))
        tmp.replace(p)
    tag, data = json.loads(p.read_text())
    if tag != stamp:
        raise ValueError("changed evidence")
    return data


def main(n, limit=None):
    (bank.BASE / "reach").mkdir(exist_ok=True)
    src = bank.ROOT / "train-index.json"
    index = json.loads(src.read_text())
    if index["source"] != bank.source():
        raise ValueError("actor changed")
    jobs = [j for j in bank.jobs() if j[0] == "train"]
    cohort = list(zip(jobs, index["hashes"], strict=True))[:limit]
    data = defaultdict(lambda: defaultdict(Counter))
    total = defaultdict(Counter)
    with ProcessPoolExecutor(n) as pool:
        for i, (h, rows) in enumerate(pool.map(cached, cohort), 1):
            for key, receipt in rows.items():
                data[h][key].update(receipt)
                total[h].update(receipt)
            if i % 100 == 0:
                print(i, len(cohort), flush=True)
    print(total)
    if limit is None:
        doc = {
            "source": {
                str(p): digest(Path(p))
                for p in (
                    src,
                    "g134_reach.py",
                    "g134_bank.py",
                    "g29_usage.py",
                    "g128_data.py",
                    "v9_data.py",
                )
            },
            "counts": data,
            "totals": total,
        }
        Path("results/graph134-reach.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
