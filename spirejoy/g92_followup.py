"""Post-training diagnostic only. Try all legal moves on natural setup hands."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import numpy as np

import g90_recheck as probe
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g56_policy import offset
from g90_opportunities import prob
from g90_recheck import HERO, TARGETS
from g92_eval import file, read
from g92_play import settings, stamp
from v8_collect import digest
from v9_data import decode


def check(task):
    k, game, key, ids = task
    s = game["opening"]
    start = min(
        j
        for _, _, offer, a, j in game["picks"]
        if offer[a][0] == 17 and offer[a][1] in ids
    )
    cmd, env = settings(k, HERO, s, True)
    env["SPIRE_TRAIL54"] = "1"
    out = []
    seen = set()
    with TemporaryDirectory() as d:
        p = Path(d) / "rows"
        cmd[5:7] = ["trace-cal", p]
        proc = execute(cmd, env)
        g = json.loads(proc.stdout)
        steps = [
            x
            for x in map(json.loads, proc.stderr.splitlines())
            if isinstance(x, list) and len(x) == 4
        ]
        if sha256(encode(steps).encode()).hexdigest() != game["trace54"]:
            raise ValueError(("bad action log", len(steps), game["steps"]))
        if any(g[t] != game[t] for t in ("picks", "floor", "won")):
            raise ValueError("wrong trajectory")
        menus = {x[0]: x for x in g["probes51"]}
        for r in decode(p):
            j = r["index"]
            if j <= start or r["dtype"] != 1 or r["n_classes"] < 2:
                continue
            hit = np.isin(r["cat"][r["cls_tok"], 17], ids) & np.isin(
                r["cls_kind"], (1, 2)
            )
            if not hit.any() or hit.all():
                continue
            _, f, _, _, act, table, *_ = menus[j]
            if f in seen:
                continue
            seen.add(f)
            z = r["logits"]
            item = probe.branch(s, g, f, act, r, hit, Path(d) / "fork")
            item["raw"] = float(prob(z - offset(table))[hit].sum())
            item["assisted"] = float(prob(z)[hit].sum())
            out.append(item)
    print(k, key, len(out), flush=True)
    return key, out


def aggregate(groups):
    valid = [[r for r in g if not r.get("censored")] for g in groups]
    valid = [g for g in valid if g]
    all_rows = [r for g in valid for r in g]
    out = {
        "picked_runs": len(groups),
        "usable_runs": len(valid),
        "fights": len(all_rows),
        "censored": sum(map(len, groups)) - len(all_rows),
        "held_trajectories": sum(r["branches"] for r in all_rows),
    }
    if not all_rows:
        return out
    for tag in ("play", "rest", "difference", "raw", "assisted"):
        out[tag] = np.mean(
            [np.mean([r[tag] for r in g], axis=0) for g in valid], axis=0
        ).tolist()
    return out


def main(n):
    result = {
        "source": digest(Path(__file__)),
        "branch": digest(Path("g90_recheck.py")),
        "fields": [
            "battle_clear",
            "terminal_joy",
            "battle_joy",
            "through",
            "after",
            "win",
        ],
        "actors": {},
    }
    for k in ("full", "practice"):
        games = read(k)[HERO]
        tasks = []
        for t in TARGETS:
            ids = [
                i for i, (kind, v) in vocab().items() if kind == "card" and name(v) == t
            ]
            tasks.extend((k, r, t, ids) for r in games if t in r["usage"])

        def binding(_, h, s, audit, arm=k):
            return settings(arm, h, s, audit)

        with patch.object(probe, "settings", binding), ThreadPoolExecutor(n) as pool:
            rows = list(pool.map(check, tasks))
        result["actors"][k] = {
            "actor": stamp(k),
            "data": digest(file(k)),
            "cards": {
                t: aggregate([g for key, g in rows if key == t]) for t in TARGETS
            },
        }
    Path("results/graph92-followup.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
