"""Check both levels of nested draft forks, excluding Pulse from all training records."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g7_run import audit
from g11_eval import wait_for
from g15_data import payment
from g16_overlap import PACKAGE
from g21_collect import BASE, ROLES, ROOT, TRAIN, digest, read, write
from g22_data import SAMPLES
from g24_sample import DATA, OUT, equal, protocol
from joyrm.joy17 import Joy17RewardModel
from v9_data import decode

RESULT = Path("results/graph24-samples.json")


def metadata():
    return {
        "script": digest(Path(__file__)),
        "reward": digest(PACKAGE),
        "greedy": digest(SAMPLES / "greedy.json"),
        "files": {
            k: digest(OUT / (k + ".json")) for k in ("plan", "inputs", "returns")
        },
    }


def validate():
    if (
        json.loads((OUT / "plan.json").read_text()) != protocol()
        or json.loads(RESULT.read_text())["source"] != metadata()
    ):
        raise ValueError("changed data")


def groups(file):
    """Each replay includes its original root, then all actions at unique locations."""
    plan = json.loads(file.with_suffix(".json").read_text())
    parent, *lines = read(file)
    roots = {p[-1]: p for p in parent["picks"]}
    it = iter(lines)
    seen = set()
    for u in it:
        i, act, r, a, n = u["fork"]
        key = f"{i}-{a}"
        menu = roots[i]
        if (
            r != 9
            or n != len(menu[2])
            or menu[0] != act
            or a not in range(n)
            or key in seen
        ):
            raise ValueError("bad root")
        seen.add(key)
        ds = plan[key]
        sub = {}
        for j, (p, y) in enumerate(zip(u["picks"], u["kg"], strict=True)):
            d = p[-1] - u["start"]
            if d not in ds:
                continue
            width = len(p[2])
            children = []
            for b in range(width):
                v = next(it, None)
                if not v or v["fork"] != [i, a, d, b, width]:
                    raise ValueError("missing action")
                if p[3] == b:
                    equal(u, v, j)
                children.append(v)
            sub[d] = (p, y, children)
        if sorted(set(ds)) != sorted(sub) or (
            ds and (len(ds) != 2 or len(sub[ds[0]][2]) != len(sub[ds[1]][2]))
        ):
            raise ValueError("unmatched second budget")
        yield menu, a, u, ds, sub
    if seen != set(plan):
        raise ValueError("incomplete file")


def label(file, greedy, judge, cfg):
    count = Counter(starts=1)
    rows = iter(decode(file.with_suffix(".tail")))
    result = {}
    for menu, a, u, ds, sub in groups(file):
        i = str(menu[-1])
        audit(u, cfg)
        value = payment(u, judge)
        if value != greedy[i][a]:
            raise ValueError("wrong root reward")
        count.update(
            roots=1,
            missing=int(not ds),
            shared=int(bool(ds) and ds[0] == ds[1]),
            root_wins=int(u["won"]),
        )
        branches = {}
        for d, (p, y, children) in sub.items():
            row = next(rows, None)
            if (
                row is None
                or row["dtype"] != 10
                or row["index"] != p[-1]
                or row["a"] != p[3]
                or p[3] != int(np.argmax(row["logits"]))
                or not np.array_equal(
                    row["logits"], np.asarray(y[-1], dtype=np.float32)
                )
                or not np.array_equal(row["cls_kind"], [k for k, _ in p[2]])
            ):
                raise ValueError(("wrong draft observation", file, d))
            ys = []
            for v in children:
                audit(v, cfg)
                ys.append(payment(v, judge))
            if ys[p[3]] != value:
                raise ValueError("factual return drift")
            branches[str(d)] = [p[-1], ys]
            count.update(
                physical_menus=1,
                factual_replays=1,
                physical_branches=len(ys),
                physical_wins=sum(v[0] for v in ys),
            )
        if ds:
            count.update(paired=1, per_arm_actions=len(sub[ds[0]][2]))
        result.setdefault(i, []).append([value, ds, branches])
        if len(result[i]) != a + 1:
            raise ValueError("order")
    if next(rows, None) is not None or {k: len(y) for k, y in result.items()} != {
        k: len(y) for k, y in greedy.items()
    }:
        raise ValueError("unequal root set")
    return result, count


def main(small):
    if json.loads((OUT / "plan.json").read_text()) != protocol():
        raise ValueError("unknown protocol")
    judge = Joy17RewardModel()
    cfg = json.loads((ROOT / BASE / "relation.json").read_text())
    greedy = json.loads((SAMPLES / "greedy.json").read_text())
    receipts, locks = {}, {}
    totals = {h: Counter() for h in ROLES}
    for s in TRAIN[:1] if small else TRAIN:
        for h in ROLES:
            tag = f"{h}-{s}"
            f = DATA / (tag + ".gz")
            wait_for(f)
            locks[tag] = [
                digest(f.with_suffix(ext)) for ext in (".gz", ".tail", ".json")
            ]
            receipts[tag], stats = label(f, greedy[tag], judge, cfg)
            totals[h].update(stats)
            print(tag, stats, flush=True)
    if not small:
        wait_for(OUT / "inputs.json")
        if locks != json.loads((OUT / "inputs.json").read_text()):
            raise ValueError("different trajectories")
        write(OUT / "returns.json", receipts)
        write(RESULT, {"source": metadata(), "totals": totals})
        validate()


if __name__ == "__main__":
    main("--small" in sys.argv)
