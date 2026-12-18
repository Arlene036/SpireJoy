"""Post-training diagnostic for the user's examples. No change to training or sampling."""

import gzip
import json
from collections import Counter, defaultdict

import canopy_collect
import chord_extend
import junction_collect
import tandem_collect
from effect_rules import load_vocab
from joy16_replay import DATA, ROOT
from joyrm.joy16 import Joy16RewardModel
from junction_data import write
from relay_context import supply
from v9_collect import read


def diagnostic():
    lookup = load_vocab()
    judge = Joy16RewardModel()
    focus = ("MASTER_PLANNER", "CORROSIVE_WAVE", "GRAND_FINALE")
    summary = defaultdict(lambda: defaultdict(Counter))
    for split, src, n in (
        ("original", junction_collect.OUT, 12),
        ("extra", chord_extend.OUT, 16),
        ("expanded", canopy_collect.OUT, 12),
        ("density", tandem_collect.OUT, 12),
    ):
        for file in sorted(src.glob("Silent-*.gz")):
            with gzip.open(file) as stream:
                parent = json.loads(next(stream))
                idx = json.loads(next(stream))["fork"][0]
            (menu,) = [p[2] for p in parent["picks"] if p[-1] == idx]
            chosen = [
                (i, lookup[c][1])
                for i, (kind, c) in enumerate(menu)
                if kind == 17 and lookup[c][1] in focus
            ]
            if not chosen:
                continue
            games = read(file)[1 : n + 1]
            ledger = read(DATA / split / file.name)[1 : n + 1]
            if len(games) != n or menu[-1][0] != 18:
                raise ValueError("incomplete comparisons")
            for pos, key in chosen:
                for label, option in (("taken", pos), ("skip", 3)):
                    tally = summary[key][label]
                    for g, r in zip(games[option::4], ledger[option::4], strict=True):
                        if (
                            g["fork"][3] != option
                            or g["deck"] != r["deck"]
                            or g["won"] != r["won"]
                        ):
                            raise ValueError("unmatched suffix")
                        inventory = Counter(k for k, _ in g["deck"])
                        tally.update(
                            ends=1,
                            wins=int(g["won"]),
                            held=int(inventory[key] > 0),
                            size=len(g["deck"]),
                        )
                        mode = supply(inventory)
                        tally[mode] += 1
                        flags = [
                            set(judge.catalog.get(k, [[], []])[int(bool(plus))])
                            for k, plus in g["deck"]
                        ]
                        for tag in ["draw", "discard", "energy"]:
                            tally["copies_" + tag] += sum(tag in f for f in flags)
                        for _, _, menu2, idx2, _ in g["picks"]:
                            for tag in ["draw", "discard", "energy"]:
                                ids = {
                                    i
                                    for i, (kind, c) in enumerate(menu2)
                                    if kind == 17
                                    and tag in judge.catalog.get(lookup[c][1], [[]])[0]
                                }
                                tally["offers_" + tag] += int(bool(ids))
                                tally["picked_" + tag] += int(idx2 in ids)
                        if g["won"]:
                            tally["won_" + mode] += 1
                            fs = judge.evaluate(r)["mechanisms"]
                            tally.update(
                                battles=len(fs),
                                acquired=sum(f["sly"]["acquired"] for f in fs),
                                paid_auto=sum(f["flow"]["paid"] for f in fs),
                                native=sum(f["sly"]["native"] for f in fs),
                                played_fights=sum(
                                    any(
                                        a[0] == "play" and a[2] == key
                                        for _, (_, _, _, a) in b["events"]
                                    )
                                    for b in r["bosses"].values()
                                ),
                            )
    ref = json.loads((ROOT / "forks.json").read_text())["options"]["Silent"]
    for key in focus:
        expected = ref[key]
        for label, k in (("taken", "wins"), ("skip", "skip_wins")):
            row = summary[key][label]
            if (row["ends"], row["wins"]) != (expected["streams"], expected[k]):
                raise ValueError("different fork outcomes")
    write(ROOT / "support.json", summary)
    print(summary["MASTER_PLANNER"])


if __name__ == "__main__":
    diagnostic()
