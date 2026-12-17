"""Aggregate paired greedy evaluations. Never imported by the learner."""

import csv
import gzip
import json
from collections import Counter
from itertools import groupby
from math import exp
from pathlib import Path
from statistics import mean

from effect_rules import load_vocab
from metrics import measure
from v5_report import CARDS, count
from v8_collect import ROLES, ROOT, files, manifest, read

DEST = Path("results/v8b-pilot")
LABELS = ("baseline", "joint")


def observed(ds):
    """Count a name once per visible turn, irrespective of copies or repeated plays."""
    seen, played, used = Counter(), Counter(), Counter()
    for d in ds:
        for _, turn in groupby(d["trace"], lambda r: (r[0], r[2])):
            rows = list(turn)
            hand = {
                c.removeprefix("CARD.").removesuffix("_CARD")
                for r in rows
                for c in r[9]
            }
            plays = [
                r[4].removeprefix("CARD.").removesuffix("_CARD")
                for r in rows
                if r[6] == "play" and r[4]
            ]
            seen.update(hand)
            played.update(hand.intersection(plays))
            used.update(plays)
    return {
        "visible_name_turns": sum(seen.values()),
        "played_name_turns": sum(played.values()),
        "cards": {
            k: {"turns_in_hand": seen[k], "turns_played": played[k], "plays": used[k]}
            for k in sorted(seen)
        },
    }


def summarize(ds, vocab):
    winners = [d for d in ds if d["outcome"] == "won"]
    sizes = [len(d["deck"]) for d in winners]
    highlights = sum(measure(d)["fun"] for d in winners)
    offered, taken = Counter(), Counter()
    skips = menus = 0
    for d in ds:
        for _, opts, c in d["picks"]:
            names = {
                i: vocab[key][1].removesuffix("_CARD")
                for i, (kind, key) in enumerate(opts)
                if kind == 17
            }
            if not names:
                continue
            menus += 1
            offered.update(set(names.values()))
            if c in names:
                taken[names[c]] += 1
            elif opts[c][0] == 18:
                skips += 1
    return (
        {
            "runs": len(ds),
            "wins": len(winners),
            "highlights": highlights,
            "win_size": mean(sizes) if sizes else None,
            "under_30": sum(x < 30 for x in sizes),
            "menus": menus,
            "skips": skips,
            "usage": observed(ds),
            "human_joy": None,
            "human_transfer": None,
        },
        offered,
        taken,
    )


def training_menus(path):
    # Decode just the reward menus from the collector's compact JSONL format.
    # A count check below guards against silent omissions after a format change.
    menus = []
    with gzip.open(path) as f:
        last = None
        for last in f:
            if b'"dtype":10,' in last:
                row = json.loads(last)
                menus.append((row["cls_kind"], row["a"], row["logits"]))
    if last is None:
        raise ValueError("Empty rollout")
    game = json.loads(last)
    for (kinds, a, _), (_, opts, c) in zip(menus, game["picks"], strict=True):
        if kinds != [k for k, _ in opts] or a != c:
            raise ValueError("Menu/action mismatch")
    game["reward_logits"] = [z for _, _, z in menus]
    return game


def probabilities(games, vocab):
    # Conditional on the visited states. Treat duplicate offers as one event.
    result = {}
    for d in games:
        for (_, opts, _), z in zip(d["picks"], d["reward_logits"], strict=True):
            peak = max(z)
            weights = [exp(x - peak) for x in z]
            total = sum(weights)
            probs = Counter()
            for (kind, key), w in zip(opts, weights, strict=True):
                if kind == 17:
                    probs[vocab[key][1].removesuffix("_CARD")] += w / total
            for name, p in probs.items():
                result.setdefault(name, []).append(p)
    return result


def compare():
    vocab = load_vocab()
    training = json.loads((ROOT / "training.json").read_text())
    for label, meta in training["data"].items():
        if manifest(label) != meta:
            raise ValueError("Mismatched sampling manifest")
    # Only aggregate community counts are read, and only after both policies are frozen.
    with Path("results/v7-paired-1000.csv").open() as f:
        references = {
            (r["role"], r["card"]): (
                int(r["community_taken"]),
                int(r["community_offered"]),
            )
            for r in csv.DictReader(f)
        }
    games = {label: [d for _, d in read(label)] for label in LABELS}

    # Publish only aggregate sizes and artifact hashes. Keep run-level metadata local.
    def public_panel(meta):
        return {
            **{k: meta[k] for k in ("build", "combat", "actor", "mode")},
            "per_role": len(meta["seeds"]),
        }

    training.pop("seed")
    training["data"] = {k: public_panel(m) for k, m in training["data"].items()}
    report = {
        "training": training,
        "evaluation": {k: public_panel(manifest(k)) for k in LABELS},
    }
    train_games = []
    for label in ("train", "train2"):
        for role, seed, path in files(label):
            d = training_menus(path)
            if d["char"] != role or int(d["seed"]) != seed:
                raise ValueError("Training rollout mismatch")
            train_games.append(d)
    table = []
    for role in ROLES:
        sub = {k: [d for d in ds if d["char"] == role] for k, ds in games.items()}
        pairs = list(zip(*sub.values(), strict=True))
        if any(a["seed"] != b["seed"] for a, b in pairs):
            raise ValueError("Unpaired panels")
        info = report[role] = {}
        seen = [d for d in train_games if d["char"] == role]
        usage, appear, chose = summarize(seen, vocab)
        probs = probabilities(seen, vocab)
        if any(len(probs.get(k, [])) != n for k, n in appear.items()):
            raise ValueError("Probability denominator mismatch")
        info["training_exposure"] = {
            k: {
                "offers": appear[k],
                "mean_offer_probability": mean(probs[k]) if k in probs else None,
                "max_offer_probability": max(probs[k]) if k in probs else None,
                "picks": chose[k],
                "active_plays": usage["usage"]["cards"].get(k, {}).get("plays", 0),
            }
            for k in CARDS[role]
        }
        offers = {}
        picks = {}
        for k, ds in sub.items():
            info[k], offers[k], picks[k] = summarize(ds, vocab)
        info["pairs"] = {
            "gained": sum(
                a["outcome"] == "lost" and b["outcome"] == "won" for a, b in pairs
            ),
            "lost": sum(
                a["outcome"] == "won" and b["outcome"] == "lost" for a, b in pairs
            ),
            "both_won": sum(a["outcome"] == b["outcome"] == "won" for a, b in pairs),
        }
        for card in sorted(set().union(*offers.values(), CARDS[role])):
            row = {"role": role, "card": card}
            for k in LABELS:
                row[k + "_taken"] = picks[k][card]
                row[k + "_offered"] = offers[k][card]
            row["community_taken"], row["community_offered"] = references.get(
                (role, card), (None, None)
            )
            table.append(row)
    return report, table


def markdown(report, table):
    result = []
    for role in ROLES:
        for k, name in zip(LABELS, ("Instinct", "V8-B"), strict=True):
            d = report[role][k]
            w, n, h = d["wins"], d["runs"], d["highlights"]
            size = "—" if not w else f"{d['win_size']:.2f}"
            result.append(
                f"| {role} | {name} | {count(w, n)} | {count(h, w)} | {count(h, n)} | {size} | {count(d['skips'], d['menus'])} |"
            )
    picks = []
    for r in table:
        if r["card"] in CARDS[r["role"]]:
            cells = [
                count(r[k + "_taken"], r[k + "_offered"])
                for k in (*LABELS, "community")
            ]
            picks.append(
                f"| {r['role']} | {r['card'].replace('_', ' ').title()} | {' | '.join(cells)} |"
            )
    return "\n".join(result), "\n".join(picks)


if __name__ == "__main__":
    report, table = compare()
    with DEST.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    DEST.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(*markdown(report, table), sep="\n\n")
