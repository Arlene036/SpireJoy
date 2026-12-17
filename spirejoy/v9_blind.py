"""Local-only, randomized V8-B / V9-3 win audit. Never imported by training."""

import argparse
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from v9_collect import ACTOR, PANEL, PARENT, ROLES, ROOT, read, weights
from v9_data import decode

DEST = ROOT / "blind"
KEY = DEST / "key.json"
COHORT = "V9-4-A10"


def draw():
    """Disjoint random pools per character. Choice depends only on the win flag."""
    rng = random.Random(94800)
    result = {}
    for role in ROLES:
        seeds = list(PANEL)
        rng.shuffle(seeds)
        rows = []
        for i, (arm, folder) in enumerate(
            [("V8-B", ROOT / "pilot"), ("V9", ROOT / "quick-4")]
        ):
            group = []
            for s in seeds[i::2]:
                (game,) = read(folder / arm / f"{role}-{s}.gz")
                if game["won"]:
                    group.append(s)
            for s in rng.sample(group, 6):
                rows.append((f"{rng.getrandbits(64):016x}", [role, arm, s]))
        rng.shuffle(rows)
        result.update(rows)
    if len(result) != 24:
        raise ValueError("invalid blind bank")
    return result


def replay(role, arm, s):
    # Rerun greedy winners with intermediate public tokens for deck and relics.
    parent = arm == "V8-B"
    source = PARENT if parent else ROOT / "r0/03/V9"
    folder = ROOT / ("pilot" if parent else "quick-4") / arm
    (game,) = read(folder / f"{role}-{s}.gz")
    dest = DEST / f"{role}-{s}.bin"
    raw = subprocess.check_output(
        [ACTOR, *weights(source), role, str(s), "panel", dest]
    )
    repeated = json.loads(raw)
    for k in ("won", "bosses", "deck", "removals", "floor"):
        if game[k] != repeated[k]:
            raise ValueError(f"replay mismatch {k}")
    if [p[:-1] for p in game["picks"]] != [p[:-1] for p in repeated["picks"]]:
        raise ValueError("reward replay mismatch")
    return game, list(decode(dest))


def display(game, rows, key):
    from v2_blind import LABELS, deck, entity, name
    from v8_model import N

    c = N.C

    def token(row, i):
        return int(row["cat"][i, c.XC["X_ID_MAIN"]])

    def card(row, i):
        up = int(row["cat"][i, c.SCTX_SLOTS.index("upgraded")])
        return entity(token(row, i)) + ("+" if up == 1 else "")

    def relics(row):
        return [
            entity(token(row, i))
            for i, sec in enumerate(row["sec"])
            if sec == c.SEC["RELIC"]
        ]

    story = []
    for (act, floor, opts, pick, _), row in zip(game["picks"], rows, strict=True):
        if row["a"] != pick or list(row["cls_kind"]) != [o[0] for o in opts]:
            raise ValueError("menu mismatch")
        choices = []
        for i, (kind, ident) in zip(row["cls_tok"], opts, strict=True):
            if kind == 17:
                if token(row, i) != ident:
                    raise ValueError("card mismatch")
                choices.append(card(row, i))
            elif kind == 18:
                choices.append("跳过")
            else:
                choices.append("其他动作")
        before = Counter()
        for i, sec in enumerate(row["sec"]):
            if sec == c.SEC["DECK"]:
                before[card(row, i)] += round(
                    float(row["cont"][i, c.SCTX_C["COUNT"]]) * 5
                )
        story.append([act, floor, choices, pick, list(before.items()), relics(row)])
    bosses = []
    for i in sorted(game["bosses"], key=int):
        b = game["bosses"][i]
        turns = defaultdict(list)
        for _, (turn, _, _, e) in b["events"]:
            if e[0] == "play":
                turns[turn].append(name(e[2]) + ("（自动）" if e[3] else ""))
            elif e[0] == "draw" and not e[3]:
                turns[turn].append("额外抽·" + name(e[2]))
            elif e[0] == "gain" and e[1] > 0:
                turns[turn].append(f"能量·+{e[1]}")
            elif e[0] == "discard":
                turns[turn].append("弃·" + name(e[2]))
            elif e[0] == "burn":
                turns[turn].append("耗·" + name(e[2]))
        bosses.append(
            [
                LABELS["encounter"].get(b["boss"] + ".title", b["boss"]),
                list(turns.items()),
            ]
        )
    return {
        "id": key,
        "deck": deck(game["deck"]),
        "bosses": bosses,
        "menus": story,
        "removals": game["removals"],
    }


def render():
    from concurrent.futures import ThreadPoolExecutor

    DEST.mkdir(exist_ok=True)
    bank = draw()
    if KEY.exists() and json.loads(KEY.read_text()) != bank:
        raise ValueError("keep existing blind key")
    cases = defaultdict(list)
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {k: pool.submit(replay, *v) for k, v in bank.items()}
        for k, f in jobs.items():
            g, r = f.result()
            cases[bank[k][0]].append(display(g, r, k))
    page = (
        Path("v9_blind.tpl")
        .read_text()
        .replace(
            "__CASES__", json.dumps(cases, ensure_ascii=False).replace("</", "<\\/")
        )
        .replace("__COHORT__", COHORT)
    )
    KEY.write_text(json.dumps(bank))
    (DEST / "review.html").write_text(page)
    print(DEST / "review.html")


def evaluate(file):
    data = json.loads(file.read_text())
    key = json.loads(KEY.read_text())
    if data["cohort"] != COHORT or set(data["responses"]) != set(key):
        raise ValueError("only reveal the result for a complete matching panel")
    groups = defaultdict(list)
    for k, (role, arm, _) in key.items():
        v = data["responses"][k]["score"]
        if type(v) is not int or v not in range(6):
            raise ValueError("score must be an integer from 0 to 5")
        groups[role, arm].append(v)
    for (role, arm), values in sorted(groups.items()):
        stats = json.loads((ROOT / "quick-4/results.json").read_text())[role][
            "policies"
        ][arm]
        for threshold in (3, 4):
            wins = sum(v >= threshold for v in values)
            print(
                role,
                arm,
                ">=",
                threshold,
                f"{wins}/{len(values)} wins",
                f"estimated {stats['W'] * wins * 100 / len(values):.1f} per 100 starts",
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", type=Path)
    args = ap.parse_args()
    if args.score:
        evaluate(args.score)
    else:
        render()
