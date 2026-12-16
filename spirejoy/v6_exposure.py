"""Post-hoc coverage of the simulator data. Never imported by a trainer."""

import json
from collections import Counter, defaultdict

from v2_env import ROLES, load
from v2_train import digest
from v4_audit import options
from v4_data import TRAIN, D
from v4_train import AGENT, BATCH
from v5_audit import telemetry
from v5_train import OUTPUT as BASE
from v6_audit import follow
from v6_eval import ROOT
from v6_train import OUTPUT


def training_rows(meta, role):
    for i, s in enumerate(TRAIN):
        producer = meta["ppo"][i // BATCH]["producer"]
        d = load(D / "train" / producer / f"{role}-{s}.gz")
        if (d["producer"], d["role"], d["seed"], d["agent"]) != (
            producer,
            role,
            s,
            meta["agent"],
        ):
            raise ValueError("Invalid PPO batch")
        yield d


def main():
    out = {}
    for label, folder in [("v5", BASE), ("v6", OUTPUT)]:
        meta = json.loads((folder / "training.json").read_text())
        if meta["agent"] != digest(AGENT):
            raise ValueError("Unexpected binary")
        out[label] = {"policy": meta["fingerprint"]}
        wins = 0
        for c in ROLES:
            runs = list(training_rows(meta, c))
            row = telemetry(c, runs)
            row.update(runs=len(runs), wins=sum(d["outcome"] == "won" for d in runs))
            wins += row["wins"]
            by_card = defaultdict(Counter)
            for d in runs:
                for p in d["path"]:
                    if p["type"] == 10:
                        opts = options(p)
                        for name in set(opts):
                            if name.startswith("other_"):
                                continue
                            by_card[name]["offers"] += 1
                        if opts[p["selected"]].startswith("other_"):
                            continue
                        chosen = by_card[opts[p["selected"]]]
                        chosen["picks"] += 1
                        chosen["picks_in_wins"] += int(d["outcome"] == "won")
            row["names_offered"] = len(by_card)
            row["names_picked"] = sum(v["picks"] > 0 for v in by_card.values())
            row["names_picked_in_wins"] = sum(
                v["picks_in_wins"] > 0 for v in by_card.values()
            )
            if c == "Silent":
                row["first_planner"] = follow(runs)
            out[label][c] = row
            print(
                label,
                c,
                row["wins"],
                row["names_picked_in_wins"],
                row["names_offered"],
                row.get("first_planner"),
            )
        if wins != sum(b["wins"] for b in meta["ppo"]):
            raise ValueError("Inconsistent outcomes")
    (ROOT / "exposure.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
