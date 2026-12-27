"""Paired 2x2 export swap before and after the delayed-win experiment."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from g57_uid import install

if __name__ in ("__main__", "__mp_main__"):
    install()
import g66_eval as old
import g67_eval as new
from g26_eval import HEROES, encode
from v8_collect import digest


def swapped(k, h, s, *, version):
    study = old if version == 66 else new
    build, combat = k.split("-")
    c, e = study.settings(build, h, s)
    c[2] = study.settings(combat, h, s)[0][2]
    if c[1] != c[-1]:
        raise ValueError("build/draft mismatch")
    return c, e


def one(job, version):
    return new.replay(job, partial(swapped, version=version))


def main(n, version):
    if version not in (66, 67):
        raise ValueError("unknown actors")
    study = old if version == 66 else new
    tag = "swap" if version == 66 else "cross"
    probe = partial(one, version=version)
    stages = ("base", "full")
    orig = {k: study.read(k) for k in stages}
    arms = {k + "-" + k: r for k, r in orig.items()}
    out = {"actors": {k: study.stamp(k) for k in stages}, "diagonal": 0, "heroes": {}}
    out.update(version=version, source=digest(Path(__file__)), samples={})
    with ProcessPoolExecutor(n) as pool:
        for k in stages:
            for h in HEROES:
                for a in orig[k][h][:4]:
                    b = pool.submit(probe, (k + "-" + k, h, a["opening"])).result()
                    if encode(a) != encode(b):
                        raise ValueError([key for key in a if a[key] != b[key]])
                    out["diagonal"] += 1
        for k in ("base-full", "full-base"):
            p = Path("runs/g67") / (tag + k + ".jsonl")
            jobs = [(k, h, s) for s in study.TEST for h in HEROES]
            meta = p.with_suffix(".lock")
            config = encode(
                {
                    "actors": out["actors"],
                    "script": out["source"],
                    "reader": digest(Path(new.__file__)),
                }
            )
            if not (
                p.exists() and meta.exists() and meta.read_text() == config + digest(p)
            ):
                t = p.with_suffix(".partial")
                with t.open("w") as f:
                    for a in pool.map(probe, jobs):
                        print(encode(a), file=f, flush=True)
                t.replace(p)
                meta.write_text(config + digest(p))
            out["samples"][k] = digest(p)
            data = list(map(json.loads, p.read_text().splitlines()))
            assert [(k, r["hero"], r["opening"]) for r in data] == jobs
            arms[k] = {h: [a for a in data if a["hero"] == h] for h in HEROES}
    for h in HEROES:
        report = {}
        for k, d in arms.items():
            v = d[h]
            report[k] = {
                **{
                    m: sum(x[m] for x in v)
                    for m in ("won", "act1", "act2", "met_boss", "met_elite", "cap")
                },
                "complete_j": mean(x["complete_j"] for x in v),
                "skip": mean(x["skip_fraction"] for x in v),
            }
        for role in ("build", "combat"):
            for fixed in stages:
                a, b = [
                    arms[("-".join((v, fixed) if role == "build" else (fixed, v)))][h]
                    for v in stages
                ]
                report[role + "_at_" + fixed] = {
                    m: [
                        sum(x[m] < y[m] for x, y in zip(a, b, strict=True)),
                        sum(x[m] > y[m] for x, y in zip(a, b, strict=True)),
                    ]
                    for m in ("act1", "met_boss", "act2", "won")
                }
        print(h, report, flush=True)
        out["heroes"][h] = report
    Path(f"results/graph67-{tag}.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
