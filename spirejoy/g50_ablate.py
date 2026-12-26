"""Post-hoc inference knockout, including inherited graph paths, on paired openings."""

import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g44_report import graph_effect
from g49_bank import actor
from g50_bank import BASE
from g50_eval import lock, read
from g50_play import BIN, config, extra
from joyrm.settled30 import evaluate, window
from v8_collect import digest
from v9_score import raw

METRICS = ("floor", "act1", "act2", "won", "complete_j")


def hand(b):
    """Cross-turn retention candidates are censored on any visible move."""
    played = {j for i, j, v in raw(b, window(b, True), True)["ledger"] if v > 0}
    events = {i: (turn, e) for i, (turn, _, _, e) in b["events"]}
    out = Counter(fights=1)
    # Zone snapshots are taken before decisions, with offset into the event list.
    for (i, t, before), (j, u, after) in zip(b["zones"], b["zones"][1:], strict=False):
        if u != t + 1:
            continue
        out["next"] += 1
        shared = set(before[0]) & set(after[0])
        if not shared:
            continue
        for idx in range(i, j):
            e = events[idx][1]
            if e[0] in ("play", "draw", "burn", "discard", "gen"):
                shared.discard(e[1])
        if not shared:
            continue
        out["retained_candidates"] += len(shared)
        used = set()
        effective = set()
        for idx, (turn, e) in events.items():
            if idx >= j and turn == u and e[0] == "play" and e[1] in shared:
                used.add(e[1])
                if idx in played:
                    effective.add(e[1])
        out["next_play"] += len(used)
        out["next_credited"] += len(effective)
    return out


def run(job):
    h, ref = job
    s = ref["opening"]
    cmd, env = actor(h, s, "cal", "-", BIN)
    env.update(extra(config("sequence50"), BASE), SPIRE_STREAM=str(STREAM))
    out = []
    for off in (False, True):
        if off:
            env.update(
                SPIRE_LINK49="0",
                SPIRE_ZERO45="1",
                SPIRE_GAIN47="0",
                SPIRE_RELATION=str(cmd[-1].parent / "off.json"),
            )
        g = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
        a = evaluate(g, full=True)
        if "cap" in g and (g["cap"][0] != "turns" or a["won"]):
            raise ValueError("unknown censoring")
        row = {
            "opening": s,
            "act1": int(a["acts"] >= 1),
            "act2": int(a["acts"] >= 2),
            "won": a["won"],
            "floor": g["floor"],
            "picks": g["picks"],
            "complete_j": a["joy"],
            "cap": int("cap" in g),
        }
        if not off and (
            any(row[k] != ref[k] for k in (*METRICS[:-1], "cap", "picks"))
            or abs(row["complete_j"] - ref["complete_j"]) > 1e-9
        ):
            raise ValueError("factual mismatch")
        row["hand"] = sum(
            (
                hand(b)
                for b in g["bosses"].values()
                if b["room"] == "boss" and b["act"] == 1
            ),
            Counter(),
        )
        out.append(row)
    return out


def main(n):
    outputs = {"source": digest(Path(__file__)), "policy": lock("sequence50")}
    by = read("sequence50")
    for h in HEROES:
        with ThreadPoolExecutor(n) as pool:
            a, b = zip(*pool.map(run, [(h, r) for r in by[h]]), strict=True)
        outputs[h] = {
            "draft_flips": graph_effect(a, b),
            "on_minus_off": contrast(a, b, METRICS),
        }
        for label, group in (("on", a), ("off", b)):
            outputs[h][label] = {
                "n": len(group),
                "totals": {k: sum(r[k] for r in group) for k in (*METRICS, "cap")},
                "hand": sum((r["hand"] for r in group), Counter()),
            }
        print(h, outputs[h], flush=True)
    Path("results/graph50-ablation.json").write_text(encode(outputs) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
