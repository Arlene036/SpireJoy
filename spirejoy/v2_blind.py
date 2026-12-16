"""Construct a development-only blind bank separate from the legacy scoring page."""

import json
import random
from collections import Counter
from itertools import groupby
from pathlib import Path

from v2_env import DEV, ROLES, ROOT, load
from v2_signal import V, clean, opt

LANG = Path("../sts2-rs/crates/sts2-workbench/data/game/localization_zhs")
LABELS = {
    k: json.loads((LANG / (k + "s.json")).read_text())
    for k in ("relic", "potion", "encounter")
}


CARD_NAMES = {
    clean(k[:-6]): v
    for k, v in json.loads((LANG / "cards.json").read_text()).items()
    if k.endswith(".title")
}


def name(k):
    return CARD_NAMES.get(clean(k), k)


def deck(items):
    return list(
        Counter(name(clean(k)) + ("+" if up else "") for k, up in items).items()
    )


def entity(i):
    ty, k = V[i]
    return LABELS.get(ty, {}).get(k + ".title", name(k) if ty == "card" else k)


def info(p):
    def group(sec):
        return [entity(t[2]) for t in p["tokens"] if t[1] == sec and t[2] > 0]

    return {
        "deck": deck(p["deck"]),
        "relics": group(8),
        "potions": group(9),
        "boss": group(23),
        "hp": p["hp"],
        "max": p["max_hp"],
        "gold": p["gold"],
    }


def upgrade_changes(prev, curr):
    """Observed count changes only. Do not infer identity or a missing event."""
    old = Counter(clean(k) for k, up in prev["deck"] if up)
    new = Counter(clean(k) for k, up in curr["deck"] if up)
    # A purchase, transformation or deletion can change the number of copies.
    total_old = Counter(clean(k) for k, _ in prev["deck"])
    total_new = Counter(clean(k) for k, _ in curr["deck"])
    return [
        f"{prev['floor']}–{curr['floor']} 层　{name(k)}+ 数量 {old[k]} → {new[k]}"
        for k in sorted(old - new)
        if total_old[k] == total_new[k]
    ]


def example(d, key):
    story = []
    before = []
    shops = []
    for step, p in enumerate(d["path"]):
        if step:
            shops.extend(upgrade_changes(d["path"][step - 1], p))
        j = p["selected"]
        if p["type"] == 10:
            choices = []
            for a, k in enumerate(p["kinds"]):
                token = next(t for t in p["tokens"] if t[0] == p["indices"][a])
                choices.append(
                    entity(token[2]) + ("+" if token[3] == 1 else "")
                    if k == 17
                    else "跳过"
                    if k == 18
                    else "其他操作"
                )
            story.append([p["act"], p["floor"], choices[j], choices, j])
            before.append(info(p))
        if p["kinds"][j] in (24, 25, 27, 31, 36, 37):
            verb = {
                24: "购买",
                25: "购买",
                27: "付费删除",
                31: "升级",
                36: "删除",
                37: "升级",
            }[p["kinds"][j]]
            shops.append(f"{p['floor']} 层　{verb}　{entity(opt(p, j))}")
    bosses = [r for r in d["trace"] if r[1] == "boss" and r[8] == 3]
    turns = []
    for t, block in groupby(
        [r for r in bosses if r[0] == bosses[-1][0]], lambda x: x[2]
    ):
        rows = list(block)
        turns.append(
            [
                t,
                rows[0][3] - rows[-1][3],
                rows[-1][5],
                [name(r[4]) for r in rows if r[6] == "play" and r[4]],
                rows[0][7],
            ]
        )
    seen = Counter()
    held = Counter()
    played = Counter()
    for _, block in groupby(bosses, lambda r: (r[0], r[2])):
        rows = list(block)
        seen.update({clean(k) for r in rows for k in r[9]})
        played.update(clean(r[4]) for r in rows if r[6] == "play" and r[4])
        if rows[-1][6] == "end_turn":
            held.update({clean(k) for k in rows[-1][9]})
    usage = [
        [name(k), seen[k], played[k], held[k]]
        for k in sorted(
            {clean(k) for k, _ in d["deck"]}, key=lambda k: (-held[k], -seen[k], k)
        )
    ]
    last = d["path"][-1]
    return {
        "id": key,
        "deck": deck(d["deck"]),
        "turns": turns,
        "story": story,
        "before": before,
        "usage": usage,
        "shops": shops,
        "relics": info(last)["relics"],
        "floor": last["floor"],
    }


def render(model):
    rng = random.Random(31415)
    cases = {}
    source = {}
    for c in ROLES:
        rows = []
        for m in ("base", model):
            data = [load(ROOT / f"dev_{m}/{c}-{s}.gz") for s in DEV]
            winners = [d for d in data if d["outcome"] == "won"]
            for d in rng.sample(winners, 12):
                key = f"{rng.getrandbits(64):016x}"
                source[key] = [c, m, d["seed"]]
                rows.append(example(d, key))
        rng.shuffle(rows)
        cases[c] = rows
    (ROOT / f"{model}-bank.json").write_text(json.dumps(source, indent=2))
    content = (
        Path("v2_blind.tpl")
        .read_text()
        .replace(
            "__CASES__",
            json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace(
                "</", "<\\/"
            ),
        )
        .replace("__RUN__", model)
    )
    Path(f"blind_{model}.html").write_text(content)


if __name__ == "__main__":
    import sys

    render(sys.argv[1])
