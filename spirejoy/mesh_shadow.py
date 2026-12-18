"""Sensitivity only. Never pass this exploratory score to the actor or the judge."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean

import numpy as np

from cohort_signals import summarize
from joyrm.mesh import MeshRewardModel
from joyrm.wake import thin
from junction_data import write
from mesh_loop import inspect
from mesh_loop import summarize as count_loops
from mesh_observe import strip
from mesh_replay import traces
from mesh_rewards import ROOT, load
from pulse_reward import Pulse
from tandem_alignment import describe
from v9_collect import ROLES
from wake_rewards import held


def shadow(y, fights):
    if not y:
        return 0.0
    j = sqrt(max(0.0, (y - 0.1) / 0.9))
    x = mean(f["conversion"]["signal"] for f in fights)
    return 0.1 + 0.9 * (j + 0.25 * (1 - j) * x) ** 2 if x else y


def main():
    table = load()
    pulses = {h: Pulse(h) for h in ROLES}
    judge = MeshRewardModel()
    streams = iter(held())
    best, example = 0, None
    seen = Counter()
    groups = defaultdict(list)
    counts = defaultdict(lambda: defaultdict(Counter))
    fights = defaultdict(list)
    checks = defaultdict(list)
    for split, key, _, training, g in traces():
        role = key.split("-")[0]
        p = pulses[role]
        cohort = "train" if training else "held"
        obs = [inspect(b) for b in g["bosses"].values()] if g["won"] else []
        fights[cohort, role].extend(obs)
        if training:
            if split == "extra":
                split = "original"
            index = seen[split, key]
            seen[split, key] += 1
            y = table[split][key][index]
            new = shadow(y, obs)
            evidence = sum(x["cycle"] for x in obs)
            if role == "Ironclad" and evidence > best:
                best, example = evidence, g
                if judge.evaluate(strip(g))["reward"] != y:
                    raise ValueError("score mismatch in selected example")
            if split != "natural":
                groups[split, key].append([new, y])
        else:
            k, prev = next(streams)
            if prev != strip(g) or key != k[0]:
                raise ValueError("holdout order mismatch")
            y = judge.evaluate(prev)["reward"]
            new = shadow(y, obs)
            checks[k].append(
                {
                    "mesh": y,
                    "shadow": new,
                    "win": g["won"],
                    "high": g["won"] and p.target(thin(prev)) >= p.reference["cut"],
                }
            )
        if (y > 0) != g["won"] or not y <= new <= 1:
            raise ValueError("unexpected reward")
        counts[cohort][role].update(
            games=1,
            wins=int(g["won"]),
            changed=int(new > y),
            total_gain=new - y,
            small=any(x["at_eight"] for x in obs),
            cycle=any(x["cycle"] for x in obs),
        )
    if seen != {
        (s, k): len(y) for s, groups_ in table.items() for k, y in groups_.items()
    }:
        raise ValueError("training order mismatch")
    delta = defaultdict(Counter)
    for (split, key), values in groups.items():
        y = np.array(values).reshape(-1, 4, 2)
        delta[key.split("-")[0]].update(
            summarize(y[:, :, 0], y[:, :, 1], split in ("density", "expanded"))
        )
    for tag, n in [("train", 2464), ("held", 784)]:
        if sum(c["games"] for c in counts[tag].values()) != n:
            raise ValueError("missing records")
        for role in ROLES:
            counts[tag][role]["bosses"] = count_loops(fights[tag, role])
    if next(streams, None) or len(checks) != 160 or len(groups) != 160:
        raise ValueError("unmatched sample")
    report = {
        "panels": counts,
        "changes": delta,
        "alignment": describe(checks, ("mesh", "shadow"), "shadow"),
    }
    write(ROOT / "loop.json", example)
    write(ROOT / "shadow.json", report)
    print(report)


if __name__ == "__main__":
    main()
