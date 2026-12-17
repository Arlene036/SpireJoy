"""Post-training diagnostics only. Card identities never select training cases."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from metrics import measure
from v5_report import CARDS
from v8_collect import digest
from v8_eval import summarize
from v8_fork import ROLES, ROOT, TEST, path, schedule, verify, weights
from v8_fork_data import coverage, runs, strict_pairs
from v8_fork_replay import LABELS, networks, replay
from v8_late import panels
from v8_model import N

DEST = Path("results/v8-fork")


def paired(a, b):
    rng = np.random.default_rng(13579)
    # Each observation is a start, not an action, branch or offer.
    ix = rng.integers(0, len(a), size=(10000, len(a)))
    result = {}
    for key, func in (
        ("victory", lambda g: g["outcome"] == "won"),
        ("highlight", lambda g: measure(g)["fun"]),
    ):
        delta = np.array(
            [int(func(x)) - int(func(y)) for x, y in zip(a, b, strict=True)]
        )
        result[key] = {
            "gained": int((delta > 0).sum()),
            "lost": int((delta < 0).sum()),
            "delta": float(delta.mean()),
            "bootstrap95": np.quantile(delta[ix].mean(1), [0.025, 0.975]).tolist(),
        }
    common = [
        len(x["deck"]) - len(y["deck"])
        for x, y in zip(a, b, strict=True)
        if x["outcome"] == y["outcome"] == "won"
    ]
    result["both_won"] = len(common)
    result["common_win_size_delta"] = sum(common) / len(common) if common else None
    return result


def active_plays(end, name):
    return sum(
        n
        for k, n in end["plays"].items()
        if k.removeprefix("CARD.").removesuffix("_CARD") == name
    )


def credit_audit(menus, vocab):
    # No filter on named cards. Count action pairs, not independent observations.
    stats = {role: Counter() for role in ROLES}
    for m in menus:
        c = stats[m["role"]]
        for winner, _ in strict_pairs(m["outcomes"]):
            if m["root"]["cls_kind"][winner] != 17:
                continue
            c["card_winning_pairs"] += 1
            name = vocab[m["offers"][winner]][1].removesuffix("_CARD")
            played = sum(
                active_plays(m["grid"][rep, winner]["end"], name) > 0
                for rep in range(len(m["outcomes"]))
            )
            c["never_actively_played"] += int(played == 0)
            c["actively_played_in_both"] += int(played == len(m["outcomes"]))
    return {r: dict(c) for r, c in stats.items()}


def exposure(menus, vocab):
    stats = {role: {k: Counter() for k in CARDS[role]} for role in ROLES}
    for m in menus:
        pairs = strict_pairs(m["outcomes"])
        selected = stats[m["role"]]
        for attempt in m["grid"].values():
            for kind, key in attempt["end"]["picks"]:
                if kind == 17:
                    card = vocab[key][1].removesuffix("_CARD")
                    if card in selected:
                        selected[card]["later_picks_all_branches"] += 1
            if not attempt["practice"]:
                continue
            for k, n in attempt["end"]["plays"].items():
                card = k.removeprefix("CARD.").removesuffix("_CARD")
                if card in selected:
                    selected[card]["plays_all_ppo_suffixes"] += n
            for row in attempt["rows"]:
                if row["dtype"] != 10:
                    continue
                opts = {}
                for i, kind in enumerate(row["cls_kind"]):
                    if kind == 17:
                        key = row["cat"][row["cls_tok"][i] * 32 + N.C.XC["X_ID_MAIN"]]
                        opts[i] = vocab[key][1].removesuffix("_CARD")
                for card in set(opts.values()).intersection(selected):
                    selected[card]["offered_in_ppo_suffixes"] += 1
                    selected[card]["chosen_in_ppo_suffixes"] += int(
                        opts.get(row["a"]) == card
                    )
        for a, (kind, key) in enumerate(
            zip(m["root"]["cls_kind"], m["offers"], strict=True)
        ):
            if kind != 17:
                continue
            name = vocab[key][1].removesuffix("_CARD")
            if name not in stats[m["role"]]:
                continue
            c = stats[m["role"]][name]
            c["options"] += 1
            c["parent_sampled"] += int(m["root"]["a"] == a)
            c["strict_better"] += sum(i == a for i, _ in pairs)
            c["strict_worse"] += sum(j == a for _, j in pairs)
            for rep in range(len(m["outcomes"])):
                attempt = m["grid"][rep, a]
                end = attempt["end"]
                count = active_plays(end, name)
                c["branches"] += 1
                c["wins"] += int(end["outcome"] == "won")
                c["played_in_branch"] += int(count > 0)
                c["practice"] += int(attempt["practice"])
                c["practice_played"] += int(attempt["practice"] and count > 0)
    return {
        r: {k: {a: int(b) for a, b in d.items()} for k, d in table.items()}
        for r, table in stats.items()
    }


def read_games(label, role):
    games = []
    for s in TEST:
        with gzip.open(path(label, role, s)) as f:
            d = json.load(f)
        if (
            (d["char"], int(d["seed"])) != (role, s)
            or d["outcome"] not in ("lost", "won")
            or d["error"]
        ):
            raise ValueError("Incomplete evaluation")
        games.append(d)
    return games


def reached():
    out = {k: Counter() for k in ROLES}
    for role, s, part, _ in schedule():
        with gzip.open(path("sample", role, s)) as f:
            for line in f:
                if b'"done":true' in line:
                    d = json.loads(line)
                    out[role][part] += sum(d["visits"])
                    break
            else:
                raise ValueError("Missing final visit counts")
    return {k: dict(v) for k, v in out.items()}


def compare():
    for k in LABELS:
        verify(k)
    report = {
        "training": json.loads((ROOT / "training.json").read_text()),
        "balance": json.loads((ROOT / "balance.json").read_text()),
        "extended": json.loads((ROOT / "extended.json").read_text()),
        "reached": reached(),
        "weights": {k: [digest(p) for p in weights(k)] for k in LABELS},
    }
    vocab = load_vocab()
    additional = panels()
    for part in ("train", "validation"):
        panel = list(runs(part))
        report[part] = {"coverage": coverage(panel), "exposure": exposure(panel, vocab)}
        report["late_" + part] = {
            "coverage": coverage(additional[part]),
            "exposure": exposure(additional[part], vocab),
        }
        report["combined_" + part] = coverage(panel + additional[part])
        report["credit_" + part] = credit_audit(panel + additional[part], vocab)
        del panel
    nets = networks()
    csv_rows = []
    with Path("results/v7-paired-1000.csv").open() as f:
        reference = {
            (r["role"], r["card"]): (
                int(r["community_taken"]),
                int(r["community_offered"]),
            )
            for r in csv.DictReader(f)
        }
    for role in ROLES:
        data = {label: read_games(label, role) for label in LABELS}
        out = report[role] = {}
        tables = {}
        cards = set(CARDS[role])
        for label, ds in data.items():
            stats, offered, taken = summarize(ds, vocab)
            stats["highlight_tags"] = dict(
                Counter(
                    t for d in ds if d["outcome"] == "won" for t in measure(d)["tags"]
                )
            )
            out[label] = stats
            tables[label] = taken, offered
            cards.update(offered)
        out["paired"] = {
            k: paired(data["fork"], ds) for k, ds in data.items() if k != "fork"
        }
        out["shop"] = {
            k: sum(g[k] for g in data["fork"])
            for k in ("shop_floors", "removals", "shop_decisions")
        }
        out["replay"] = replay(role, data["fork"], nets)
        for card in sorted(cards):
            entry = {"role": role, "card": card}
            for k in (*LABELS, "community"):
                x, n = (
                    reference.get((role, card), (0, 0))
                    if k == "community"
                    else (tables[k][0][card], tables[k][1][card])
                )
                entry.update(
                    {
                        k + "_taken": x,
                        k + "_offered": n,
                        k + "_pick_rate": f"{x / n:.6f}" if n else "",
                    }
                )
            csv_rows.append(entry)
        print(role, out["paired"], out["replay"]["counts"], flush=True)
    DEST.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    with DEST.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__ == "__main__":
    compare()
