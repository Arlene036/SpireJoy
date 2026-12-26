"""Post-hoc stress test. Change only the explicit graph coefficient at inference."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g44_report import graph_effect
from g49_bank import actor
from g50_bank import BASE
from g50_eval import lock, read
from g50_play import BIN, config, extra
from joyrm.settled30 import evaluate
from v8_collect import digest


def play(job):
    r, gain = job
    cmd, env = actor(r["hero"], r["opening"], "cal", "-", BIN)
    env.update(extra(config("sequence50"), BASE), SPIRE_STREAM=str(STREAM))
    env["SPIRE_GAIN47"] = str(gain)
    g = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
    v = evaluate(g, full=True)
    return {
        "opening": r["opening"],
        "cap": int("cap" in g),
        "floor": g["floor"],
        "won": v["won"],
        "act1": int(v["acts"] >= 1),
        "act2": int(v["acts"] >= 2),
        "complete_j": v["joy"],
        "picks": g["picks"],
    }


def counts(rows, vocab):
    out = {}
    for r in rows:
        for _, _, opts, a, _ in r["picks"]:
            names = [
                vocab[i][1].removesuffix("_CARD") if k == 17 else None for k, i in opts
            ]
            for name in set(names) - {None}:
                z = out.setdefault(name, [0, 0])
                z[0] += int(names[a] == name)
                z[1] += 1
    return out


def main(n):
    ref = read("sequence50")
    vocab = load_vocab()
    metrics = ("floor", "won", "act1", "act2", "complete_j", "cap")
    report = {"source": digest(Path(__file__)), "actor": lock("sequence50")}
    for h in HEROES:
        base = ref[h]
        for r in base[::100]:
            same = play((r, config("sequence50")["gain"]))
            if (
                any(r[k] != same[k] for k in (*metrics[:-2], "cap", "picks"))
                or abs(r["complete_j"] - same["complete_j"]) > 1e-10
            ):
                raise ValueError("replay changed")
        report[h] = {"base": counts(base, vocab)}
        for gain in (1.0, 4.0):
            with ThreadPoolExecutor(n) as pool:
                rows = list(pool.map(play, [(r, gain) for r in base]))
            m = {k: sum(r[k] for r in rows) for k in metrics}
            report[h][str(int(gain))] = {
                "draft_flips": graph_effect(rows, base),
                "totals": m,
                "paired": contrast(rows, base, metrics),
                "picks": counts(rows, vocab),
            }
            print(h, gain, m, flush=True)
    Path("results/graph50-gain.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
