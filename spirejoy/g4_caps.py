"""Complete-case sensitivity for every terminal censored by the simulator."""

import json
from pathlib import Path

from effect_rules import load_vocab
from g4_eval import CELLS, REPORT
from g4_guard import GUARD
from joyrm.joy16 import Joy16RewardModel
from kg_report import observe_run
from kg_run import EVAL, GRAPH, ROLES, check, digest, read, write
from pulse_reward import Pulse

OUT = Path("results/graph4-caps.json")


def run():
    summary = json.loads(REPORT.read_text())
    groups = json.loads(GRAPH.read_text())["roles"]
    judge = Joy16RewardModel()
    vocab = load_vocab()
    out = {"sim": digest(GUARD), "affected": {}, "complete_only": {}}
    drop = set()
    for label, scale, _ in CELLS:
        src = check(label, scale, False)
        censored = []
        for h in ROLES:
            for s in EVAL:
                path = src / f"{h}-{s}.gz"
                (g,) = read(path)
                if "cap" in g:
                    if g["won"] or json.loads(
                        path.with_suffix(".cap.json").read_text()
                    ) != {"sim": digest(GUARD), "cap": g["cap"], "floor": g["floor"]}:
                        raise ValueError("unverified cap")
                    drop.add((h, s))
                    censored.append([h, g["floor"], *g["cap"]])
        out["affected"][label + str(scale)] = censored
    for label, scale, _ in CELLS:
        name = label + str(scale)
        data = summary["cells"][name]
        src = check(label, scale, False)
        counts = {h: [data[h][k] for k in ["runs", "wins", "high"]] for h in ROLES}
        for h, s in sorted(drop):
            (g,) = read(src / f"{h}-{s}.gz")
            row = observe_run(g, h, name, judge, Pulse(h), vocab, groups)
            counts[h][0] -= 1
            counts[h][1] -= row["wins"]
            counts[h][2] -= row["high"]
        out["complete_only"][name] = counts
    write(OUT, out)
    print(out["affected"])


if __name__ == "__main__":
    run()
