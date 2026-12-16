"""One-decision interventions from exported development labels. No test inputs."""

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch

from v2_blind import entity, name
from v2_env import ROOT, load, run, store
from v2_signal import opt
from v2_train import actor_for, restore

OUT = ROOT / "choices1"


def actions():
    bank = json.loads((ROOT / "blend-bank.json").read_text())
    data = json.loads((ROOT / "responses.json").read_text())["feedback"]
    for key, r in data.items():
        c, m, s = bank[key]
        d = load(ROOT / f"dev_{m}/{c}-{s}.gz")
        assert d["outcome"] == "won"
        for j, (a, b) in sorted(r["choices"].items(), key=lambda t: int(t[0])):
            assert d["path"][int(j)]["selected"] == a
            yield d, m, int(j), b, "选牌"


def label(p, i):
    return "跳过" if p["kinds"][i] == 18 else entity(opt(p, i))


def intervention(args, policy):
    d, m, j, b, source = args
    p = d["path"][j]
    a = p["selected"]

    def player(c, t, h, path):
        i = len(path)
        if i <= j:
            old = d["path"][i]
            assert (
                old["tokens"] == t["tokens"]
                and old["actions"] == t["actions"]
                and h == d["trace"][: old["seen"]]
            )
            return b if i == j else old["selected"]
        return t["teacher"] if m == "base" else policy(c, t, h, path)

    out = OUT / f"{m}-{d['seed']}-{j}-{b}.gz"
    if a == b:
        new = d
    else:
        if not out.exists():
            new = run(d["role"], d["seed"], player)
            store(out, new)
        new = load(out)
        assert new["path"][j]["selected"] == b

    def boss(r):
        rows = [x for x in r["trace"] if x[1] == "boss" and x[8] == 3]
        return len({(x[0], x[2]) for x in rows})

    def plays(r, i):
        return sum(
            x[6] == "play" and x[4] and name(x[4]) == label(p, i) or 0
            for x in r["trace"][p["seen"] :]
        )

    return [
        d["role"],
        d["seed"],
        j,
        p["floor"],
        m,
        source,
        label(p, a),
        label(p, b),
        a == b,
        new["outcome"],
        new["floor"],
        len(d["deck"]),
        len(new["deck"]),
        boss(d),
        boss(new),
        plays(d, a),
        plays(new, b),
    ]


def extra():
    file = OUT / "extra.json"
    if not file.exists():
        return
    for role, seed, j, title in json.loads(file.read_text()):
        d = load(ROOT / f"dev_base/{role}-{seed}.gz")
        p = d["path"][j]
        i = next(i for i in range(len(p["actions"])) if label(p, i) == title)
        yield d, "base", j, i, "备注假设"


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = actor_for(restore("blend").eval())
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        result = list(
            pool.map(lambda args: intervention(args, policy), [*actions(), *extra()])
        )
    with (OUT / "forks.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "角色",
                "种子",
                "序号",
                "层",
                "原策略",
                "来源",
                "原选",
                "替代",
                "相同",
                "改选结局",
                "终止层",
                "原局终局张数",
                "改选终局张数",
                "原三幕Boss回合",
                "改选三幕Boss回合",
                "原选同名后续打出",
                "改选同名后续打出",
            ]
        )
        w.writerows(result)
    print(Counter((r[5], r[8], r[9]) for r in result))
