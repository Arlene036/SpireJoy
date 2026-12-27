"""Post-hoc swap of reward-screen draft weights only. All combat uses full."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from g57_uid import install

if __name__ in ("__main__", "__mp_main__"):
    install()

from g26_eval import HEROES, encode
from g67_eval import replay
from g68_eval import read
from g68_play import ARMS, BASE, TEST, settings, stamp
from g68_transfer import FIELDS, STAGES, configure, difference
from v8_collect import digest


def split(key, h, s):
    other, draft = key.split("-")
    c, e = configure(other + "-full", h, s)
    c[-1] = settings(draft, h, s)[0][-1]
    return c, e


def one(job):
    r = replay(job, split, ARMS)
    return {k: r[k] for k in (*FIELDS, "hero", "opening", "trace54")}


def main(n):
    source = BASE / "swap-base-full.jsonl"
    with source.open() as f:
        meta = json.loads(next(f))
        old = list(map(json.loads, f))
    if (
        meta["actors"] != {k: stamp(k) for k in STAGES}
        or len(old) != 2 * len(TEST)
        or meta["code"] != digest(Path("g68_transfer.py"))
    ):
        raise ValueError("reference mismatch")
    out = {
        "actors": meta["actors"],
        "reference": digest(source),
        "source": digest(Path(__file__)),
        "heroes": {},
    }
    data = {
        ("full", "full"): read("full"),
        ("base", "base"): {h: [x for x in old if x["hero"] == h] for h in HEROES},
    }
    with ProcessPoolExecutor(n) as pool:
        for k in STAGES:
            for h in HEROES:
                r = data[k, k][h]
                if [x["opening"] for x in r] != TEST:
                    raise ValueError("changed openings")
                for y in r[:3]:
                    if any(
                        y[t] != v
                        for t, v in pool.submit(one, (k + "-" + k, h, y["opening"]))
                        .result()
                        .items()
                    ):
                        raise ValueError("different diagonal")
        for b, d in (STAGES, STAGES[::-1]):
            key = b + "-" + d
            path = BASE / f"draft-{key}.jsonl"
            jobs = [(key, h, s) for s in TEST for h in HEROES]
            header = encode(out)
            if not path.exists():
                path.write_text(header + "\n")
            with path.open() as f:
                if next(f).strip() != header:
                    raise ValueError("different inputs")
                rows = list(map(json.loads, f))
            with path.open("a") as f:
                for x in pool.map(one, jobs[len(rows) :]):
                    print(encode(x), file=f, flush=True)
                    rows.append(x)
            if [(key, x["hero"], x["opening"]) for x in rows] != jobs:
                raise ValueError("changed order")
            data[b, d] = {h: [r for r in rows if r["hero"] == h] for h in HEROES}
            out[key] = digest(path)
            print(
                key, [sum(x["act1"] for x in data[b, d][h]) for h in HEROES], flush=True
            )
    for h in HEROES:
        entry = out["heroes"][h] = {"groups": {}}
        for (b, d), by in data.items():
            entry["groups"][b + "-" + d] = {
                k: (
                    sum(x[k] for x in by[h])
                    if k in ("act1", "act2", "won", "high", "met_boss", "cap")
                    else mean(x[k] for x in by[h])
                )
                for k in FIELDS
            }
        for k in STAGES:
            entry["draft_at_" + k] = difference(data[k, "full"][h], data[k, "base"][h])
            entry["other_at_" + k] = difference(data["full", k][h], data["base", k][h])
    Path("results/graph68-build.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
