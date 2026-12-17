"""Count independent parent runs behind the fixed batch. Evaluation only."""

import csv
import json
from collections import Counter, defaultdict

from effect_rules import load_vocab
from v8_fork_replay import DISCARD_EXAMPLES
from v8_model import N
from v9_collect import ROLES, read
from v9_data import decode
from v98_run import BLOCK, OUT, PREV


def describe(items, *, silent=False):
    """A menu group can have multiple distinct public decks and relics."""
    picked = [x for x in items if x["chosen"]]
    result = {
        "first_picked_floor": min((x["floor"] for x in picked), default=None),
        "last_picked_floor": max((x["floor"] for x in picked), default=None),
    }
    for label, rows in (("offered", items), ("picked", picked)):
        result[label] = len(rows)
        result[label + "_parents"] = len({x["parent"] for x in rows})
        result[label + "_menu_groups"] = len(
            {(x["parent"], x["floor"], x["menu"]) for x in rows}
        )
        for n in range(3):
            result[label + f"_act{n + 1}"] = sum(x["act"] == n + 1 for x in rows)
        if silent:
            for n in range(4):
                result[label + "_discard_" + ("3plus" if n == 3 else str(n))] = sum(
                    min(3, x["discard"]) == n for x in rows
                )
    return result


def run(*, out=OUT, source=PREV, block=BLOCK):
    vocab = load_vocab()
    with (out / "coverage.csv").open() as f:
        counts = {(r["role"], r["choice"]): int(r["draws"]) for r in csv.DictReader(f)}
    records = []
    for role in ROLES:
        data = defaultdict(list)
        natural, roots = Counter(), Counter()
        for seed in block:
            file = source / "train" / f"{role}-{seed}.gz"
            games = read(file)
            rows = {
                r["index"]: r
                for r in decode(file.with_suffix(".bin"))
                if r["dtype"] == 10
            }
            forced = {g["fork"][0] for g in games[1:]}
            for seq, g in enumerate(games):
                for act, floor, opts, choice, ix in g["picks"]:
                    names = {
                        j: vocab[idx][1].removesuffix("_CARD")
                        for j, (kind, idx) in enumerate(opts)
                        if kind == 17
                    }
                    if not seq:
                        natural.update(set(names.values()))
                        if ix in forced:
                            roots.update(set(names.values()))
                        continue
                    row = rows[ix]
                    if (
                        not g["start"] <= ix < g["end"]
                        or row["a"] != choice
                        or any(
                            row["cat"][row["cls_tok"][j], N.C.XC["X_ID_MAIN"]] != idx
                            for j, (kind, idx) in enumerate(opts)
                            if kind == 17
                        )
                        or list(row["cls_kind"]) != [kind for kind, _ in opts]
                    ):
                        raise ValueError("reward action mismatch")
                    discard = None
                    if role == "Silent":
                        discard = 0
                        for j in (row["sec"] == N.C.SEC["DECK"]).nonzero()[0]:
                            idx = int(row["cat"][j, N.C.XC["X_ID_MAIN"]])
                            if vocab[idx][1].removesuffix("_CARD") in DISCARD_EXAMPLES:
                                discard += round(
                                    5 * float(row["cont"][j, N.C.SCTX_C["COUNT"]])
                                )
                    for name in set(names.values()):
                        data[name].append(
                            {
                                "parent": seed,
                                "act": act,
                                "floor": floor,
                                "menu": tuple(sorted(map(tuple, opts))),
                                "discard": discard,
                                "chosen": names.get(choice) == name,
                            }
                        )
        for card in sorted(natural.keys() | data.keys()):
            row = describe(data[card], silent=role == "Silent")
            if row["picked"] != counts.get((role, card), 0):
                raise ValueError("inconsistent action audit")
            records.append(
                dict(
                    role=role,
                    card=card,
                    natural_offers=natural[card],
                    fork_menus=roots[card],
                    **row,
                )
            )
    if sum(r["picked"] for r in records) != sum(
        n for (_, k), n in counts.items() if k not in ("SKIP", "OTHER")
    ):
        raise ValueError("incomplete card ledger")
    with (out / "support.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in records for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)
    summary = {}
    for role in ROLES:
        rows = [r for r in records if r["role"] == role and r["offered"]]
        summary[role] = {
            "offered_identities": len(rows),
            "never_taken": sum(not r["picked"] for r in rows),
            "taken_in_only_one_parent": sum(r["picked_parents"] == 1 for r in rows),
            "taken_in_multiple_parents": sum(r["picked_parents"] > 1 for r in rows),
            "multiple_picks_but_one_menu_group": sum(
                r["picked"] > 1 and r["picked_menu_groups"] == 1 for r in rows
            ),
        }
    (out / "support.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    run()
