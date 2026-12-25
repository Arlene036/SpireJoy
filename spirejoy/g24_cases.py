"""Post-fit behavior audit. Pick the first opening in each prespecified discordance cell."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g21_offer_gap as margins
from g21_collect import read, write
from g22_examples import (
    Joy17RewardModel,
    Pulse,
    deck,
    inspect,
    mesh_observe,
    strip,
    thin,
)
from g24_run import FOLDER, MAIN, OUT, ROLES, TEST, prepare, relation

DEST = Path("results/graph24.json")


def signature(g):
    # Compare the observations only. Identical reward history does not imply the same shop or path.
    return [(p[0], p[1], p[2], p[3]) for p in g["picks"]]


def inspect_role(hero):
    pulse = Pulse(hero)
    judge = Joy17RewardModel()
    counts = {k: Counter() for k in ("win", "random", "broad")}
    cases = {}
    for s in TEST:
        games = {k: read(FOLDER / k / f"{hero}-{s}.gz")[0] for k in MAIN}
        values = {}
        for k, g in games.items():
            g.pop("kg")
            if g["won"]:
                values[k] = pulse.target(thin(mesh_observe.strip(strip(g))))
        main = games["guide"]
        for k, t in counts.items():
            other = games[k]
            same = signature(main) == signature(other)
            identical = sorted(main["deck"]) == sorted(other["deck"])
            t.update(
                runs=1, same_draft_record=int(same), same_final_list=int(identical)
            )
            if k not in values or "guide" not in values:
                continue
            t.update(
                common_wins=1,
                common_same_list=int(identical),
                common_same_draft=int(same),
                common_same_bosses=int(main["bosses"] == other["bosses"]),
            )
            delta = int(values["guide"] >= pulse.reference["cut"]) - int(
                values[k] >= pulse.reference["cut"]
            )
            if not delta:
                continue
            cell = "gain" if delta > 0 else "loss"
            t.update([cell])
            if identical:
                t.update([cell + "_same_list"])
            if k != "win" or cell in cases:
                continue
            record = cases[cell] = {"opening": s, "threshold": pulse.reference["cut"]}
            for a, g in games.items():
                out = record[a] = {
                    "wins": int(g["won"]),
                    "cards": deck(g["deck"]),
                    "size": len(g["deck"]),
                }
                if g["won"]:
                    out.update(
                        pulse=values[a],
                        joy=judge.evaluate(g)["joy"],
                        fights=[inspect(b) for b in g["bosses"].values()],
                    )
    return counts, cases


def main():
    locks = {k: prepare(k) for k in MAIN}
    ref = json.loads(DEST.read_text())
    if ref["subset_only"] or locks != {k: ref["locks"][k] for k in MAIN}:
        raise ValueError("missing comparison")
    weight = relation("guide")["lambda"]
    offers = {"lambda": weight, "lock": locks["guide"], "runs_per_role": len(TEST)}
    totals = {"locks": locks}
    examples = {"locks": locks}
    with patch.object(margins, "FOLDER", FOLDER):
        for h in ROLES:
            counts, cases = inspect_role(h)
            for k, t in counts.items():
                table = ref["transitions"]["guide-" + k][h]
                if (
                    table["common_wins"] != t["common_wins"]
                    or table["table"][1][2] != t["gain"]
                    or table["table"][2][1] != t["loss"]
                ):
                    raise ValueError("shifted classification")
            totals[h] = counts
            examples[h] = cases
            offers[h] = margins.audit(h, TEST, weight)
            for name, v in ref["cells"]["guide"][h]["picks"].items():
                if v != [offers[h][name]["selected"], offers[h][name]["menus"]]:
                    raise ValueError("exposure")
            print(h, counts, flush=True)
    write(Path("results/graph24-same.json"), totals)
    write(Path("results/graph24-offers.json"), offers)
    write(OUT / "examples.json", examples)


if __name__ == "__main__":
    main()
