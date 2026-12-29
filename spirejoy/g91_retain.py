"""Profile held-out actions and restore pre-existing setup hands without training on them."""

import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g56_policy import offset
from g89_play import settings as original
from g90_play import settings as control
from g90_recheck import HERO, TARGETS
from g90_transfer import read
from g91_play import BASE, settings, stamp
from v8_collect import digest
from v9_data import decode

REFERENCE = Path("runs/g90/recheck.json")
CACHE = BASE / "offsets.json"


def profile():
    counts = Counter()
    for h in HEROES:
        for s in range(224000100, 224000108):
            c, e = settings("prior", h, s, False)
            p = execute(c, e)
            a = execute(*control("long", h, s, False))
            if (p.stdout, p.stderr) != (a.stdout, a.stderr):
                raise ValueError("prior replay differs")
            counts["prior_runs"] += 1
            c, e = settings("prior_retain", h, s, False)
            e["SPIRE_COUNT91"] = "1"
            saved = execute(c, e)
            logs = [json.loads(x) for x in saved.stderr.splitlines()]
            game = json.loads(saved.stdout)
            if len(logs) != 3 * len(game["probes51"]):
                raise ValueError("world count mismatch")
            for (n, tests, changes), probe in zip(
                logs, [p for p in game["probes51"] for _ in range(3)], strict=True
            ):
                if not (n == len(probe[5][0]) and 0 <= changes <= tests <= 3 * n):
                    raise ValueError("invalid search diagnostics")
                counts.update(
                    reference_lines=n, extra_lines=tests, improvements=changes, worlds=1
                )
            if s % 4 == 0:
                del e["SPIRE_COUNT91"]
                e["SPIRE_CHECK51"] = "1"
                if execute(c, e).stdout != saved.stdout:
                    raise ValueError("blindfold replay drift")
                counts["blind_replays"] += 1
    return counts


def measure(key, menus):
    cuts = {}
    data = []
    with TemporaryDirectory() as d:
        for seed, r in menus:
            if seed not in cuts:
                c, e = original("full", HERO, seed, False)
                e["SPIRE_TRAIL54"] = "1"
                cuts[seed] = json.loads(execute(c, e).stdout)["trace54"]
            j = r["index"]
            c, e = settings("prior_retain", HERO, seed, False)
            e.update(SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(cuts[seed][:j]))
            p = Path(d) / "rows"
            c[5:7] = ["trace-cal", p]
            run = json.loads(execute(c, e).stdout)
            z = next(decode(p))
            table = run["probes51"][0]
            if (
                run["restart62"] != j
                or run["trace54"][:j] != cuts[seed][:j]
                or table[0] != j
                or any(
                    not np.array_equal(z[k], r[k])
                    for k in z
                    if k not in ("a", "logits", "logp", "value")
                )
            ):
                raise ValueError("inconsistent replay")
            data.append([seed, j, offset(table[5]).tolist()])
    print(key, len(data), flush=True)
    return data


def snapshots():
    ref = json.loads(REFERENCE.read_text())["cards"]
    return {key: read(key, ref[key]) for key in TARGETS}


def lock():
    return {
        "panel": digest(REFERENCE),
        "source": digest(Path(__file__)),
        "runner": stamp("prior_retain"),
    }


def save():
    captures = {k: measure(k, m) for k, m in snapshots().items()}
    CACHE.write_text(
        encode({"meta": lock(), "profile": profile(), "captures": captures})
    )


def report():
    import torch

    from g81_gate import predict
    from g91_audit import actor

    torch.set_num_threads(1)
    local = json.loads(CACHE.read_text())
    if lock() != local["meta"]:
        raise ValueError("cache changed")
    out = {**lock(), "cache": digest(CACHE), "profile": local["profile"], "cards": {}}
    for key, ms in snapshots().items():
        for (seed, r), (s, j, x) in zip(ms, local["captures"][key], strict=True):
            if seed != s or r["index"] != j or len(x) != r["n_classes"]:
                raise ValueError("menu changed")
            r["retain"] = np.array(x)
        out["cards"][key] = rec = {"menus": len(ms), "runs": len({s for s, _ in ms})}
        for k in ("binary", "prior", "shared", "full"):
            acts = {}
            for label in ("raw", "prior_long", "retain"):
                for _, r in ms:
                    r["edge"] = np.zeros((r["n_classes"], 10), np.float32)
                    if label != "raw":
                        r["edge"][:, 0] = r[label]
                acts[label] = predict(actor(k), ms)
            rec[k] = {
                label: {
                    "mass": float(
                        np.mean(
                            [x[r["hit"]].sum() for x, (_, r) in zip(p, ms, strict=True)]
                        )
                    ),
                    "top": sum(
                        int(r["hit"][x.argmax()])
                        for x, (_, r) in zip(p, ms, strict=True)
                    ),
                }
                for label, p in acts.items()
            }
            rec[k]["changed_top"] = sum(
                int(x.argmax() != y.argmax())
                for x, y in zip(acts["prior_long"], acts["retain"], strict=True)
            )
    Path("results/graph91-retain.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["cache"]:
        save()
    else:
        report()
