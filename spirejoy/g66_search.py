"""Post hoc only. Separate neural and one-turn lookahead scores on the same legal menus."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g54_usage import REPORT
from g56_policy import offset
from g66_eval import file, read, settings
from v8_collect import digest
from v9_data import decode


def score(z, hit):
    z = np.asarray(z, dtype=float)
    p = np.exp(z - z.max())
    return float(p[hit].sum() / p.sum()), int(hit[z.argmax()])


def inspect(job):
    k, h, r, starts, mapping = job
    c, e = settings(k, h, r["opening"], False)
    rows = []
    with TemporaryDirectory() as d:
        p = Path(d) / "play.bin"
        c[5:7] = ["trace-cal", p]
        g = json.loads(execute(c, e).stdout)
        if any(g[t] != r[t] for t in ("won", "floor", "picks")):
            raise ValueError("mismatched game")
        probes = {x[0]: x for x in g["probes51"]}
        seen = set()
        for v in decode(p):
            i = v["index"]
            if v["dtype"] != 1 or i not in probes or i <= min(starts.values()):
                continue
            ids = v["cat"][v["cls_tok"], 17]
            action = np.isin(v["cls_kind"], [1, 2])
            for name in {mapping.get(x) for x in ids[action]}.intersection(starts):
                if i <= starts[name]:
                    continue
                mask = action & np.array([mapping.get(x) == name for x in ids])
                _, f, turn, _, _, q, _, decision = probes[i]
                z = v["logits"]
                bonus = offset(q)
                if decision is not None or z.shape != bonus.shape:
                    raise ValueError("inconsistent lookahead")
                slot = (f, turn, name)
                rows.append(
                    (
                        h,
                        name,
                        slot not in seen,
                        *score(z - bonus, mask),
                        *score(z, mask),
                        int(mask[v["a"]]),
                    )
                )
                seen.add(slot)
    return rows


def aggregate(rows):
    return {
        "n": len(rows),
        "neural_p": sum(x[3] for x in rows) / len(rows),
        "neural_top": sum(x[4] for x in rows),
        "joint_p": sum(x[5] for x in rows) / len(rows),
        "joint_top": sum(x[6] for x in rows),
        "played": sum(x[7] for x in rows),
    }


def main():
    src = Path("results/graph66-execution.json")
    logged = json.loads(src.read_text())
    mapping = {
        i: v.removesuffix("_CARD")
        for i, (t, v) in load_vocab().items()
        if t == "card" and v.removesuffix("_CARD") in REPORT
    }
    out = {"source": digest(Path(__file__)), "execution": digest(src)}
    with ThreadPoolExecutor(2) as pool:
        for k in ("full", "deep", "boost"):
            if digest(file(k)) != logged["files"][k]:
                raise ValueError("different actor")
            jobs = []
            for h, rows in read(k).items():
                for r in rows:
                    starts = {}
                    for _, _, opts, a, i in r["picks"]:
                        if opts[a][0] == 17 and opts[a][1] in mapping:
                            starts.setdefault(mapping[opts[a][1]], i)
                    if starts:
                        jobs.append((k, h, r, starts, mapping))
            all_rows = [u for rr in pool.map(inspect, jobs) for u in rr]
            out[k] = {}
            for hero, name in sorted({u[:2] for u in all_rows}):
                rec = [u for u in all_rows if u[:2] == (hero, name)]
                group = out[k].setdefault(hero, {})[name] = {
                    "all": aggregate(rec),
                    "first_in_turn": aggregate([u for u in rec if u[2]]),
                }
                ref = logged[k][hero][name]
                if (
                    len(rec) != ref["searches"]
                    or group["first_in_turn"]["n"] != ref["search_turns"]
                ):
                    raise ValueError("different coverage")
            print(k, out[k]["Silent"].get("MASTER_PLANNER"), flush=True)
    Path("results/graph66-search.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
