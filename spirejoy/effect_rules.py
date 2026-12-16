"""Typed, partial mechanics annotations. No policy weights, card preferences or text."""

import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path("runs/effects")
VOCAB = Path("../sts2-rs/crates/sts2-e2e/data/vocab_v0111.tsv")
SOURCE_BUILD = "v0.115.0"


def load_vocab():
    return {
        int(t[0]): (t[1], t[2])
        for line in VOCAB.read_text().splitlines()
        if line and not line.startswith("#") and len(t := line.split("\t")) == 3
    }


# Minimal relations for the two pilot roles. A rule is a tuple, not a rating.
# when | condition | operation | object | duration | numeric parameter (optional)
# "base" / "up" conditions are evaluated per copy. Other predicates stay symbolic.
# Sources are local v0.115.0 IL, see EFFECTS.md. Partial annotations only.
MANUAL = {
    "JUGGLING_CARD": ["attack nth_this_turn copy played_attack combat 3"],
    "THRASH": [
        "play random_hand_attack exhaust attack instant",
        "exhaust selected_attack scale_damage this_card combat",
    ],
    "SECOND_WIND": [
        "play all_nonattacks exhaust hand instant",
        "exhaust per_selected block self instant",
    ],
    "FIEND_FIRE": [
        "play all exhaust hand instant",
        "play per_exhaust hit enemy instant",
    ],
    "BURNING_PACT": [
        "play selected exhaust hand instant 1",
        "play always draw self instant",
    ],
    "TRUE_GRIT": [
        "play base exhaust random_hand instant 1",
        "play up exhaust chosen_hand instant 1",
    ],
    "FEEL_NO_PAIN_CARD": ["exhaust own block self combat"],
    "DARK_EMBRACE_CARD": ["exhaust own draw self combat"],
    "JUGGERNAUT_CARD": ["block own damage random_enemy combat"],
    "ASHEN_STRIKE": ["play exhaust_count scale_damage this_card instant"],
    "BODY_SLAM": ["play block_value scale_damage this_card instant"],
    "BLOODLETTING": [
        "play always hp_loss self instant 3",
        "play base energy self instant 2",
        "play up energy self instant 3",
    ],
    "OFFERING": [
        "play always hp_loss self instant 6",
        "play always energy self instant 2",
        "play base draw self instant 3",
        "play up draw self instant 5",
    ],
    "INFLAME": ["play always strength self combat"],
    "FIGHT_ME": [
        "play always strength self combat",
        "play always strength enemy combat",
    ],
    "TWIN_STRIKE": ["play always multi_hit enemy instant"],
    "IRON_WAVE": ["play always block self instant", "play always hit enemy instant"],
    "ANGER": ["play always copy this_card instant"],
    "POMMEL_STRIKE": ["play always draw self instant"],
    "SHRUG_IT_OFF": ["play always block self instant", "play always draw self instant"],
    "BATTLE_TRANCE": [
        "play always draw self instant",
        "play always prevent_draw self turn",
    ],
    "ADRENALINE": [
        "play always draw self instant 2",
        "play base energy self instant 1",
        "play up energy self instant 2",
    ],
    "GRAND_FINALE": [
        "playable draw_pile_empty require self instant",
        "play always hit all_enemies instant",
    ],
    "CORROSIVE_WAVE": ["draw own poison all_enemies turn"],
    "ENVENOM_CARD": ["damage powered_attack_unblocked poison damaged_enemy combat"],
    "NOXIOUS_FUMES_CARD": ["turn_start own poison all_enemies combat"],
    "SNECKO_SKULL": [
        "poison applied_by_owner increase_poison affected_enemy passive 1"
    ],
    "CLOAK_AND_DAGGER": [
        "play always block self instant",
        "play base create_shiv hand instant 1",
        "play up create_shiv hand instant 2",
    ],
    "LEADING_STRIKE": ["play always create_shiv hand instant"],
    "BLADE_DANCE": ["play always create_shiv hand instant"],
    "BLADE_OF_INK": [
        "play always create_shiv hand instant",
        "play always enchant shiv instant",
    ],
    "INFINITE_BLADES_CARD": ["before_hand_draw own create_shiv hand combat"],
    "ACCURACY_CARD": ["damage powered_shiv scale_damage shiv combat"],
    "SNAKEBITE": ["play always poison enemy instant"],
    "DEADLY_POISON": ["play always poison enemy instant"],
    "POISONED_STAB": [
        "play always hit enemy instant",
        "play always poison enemy instant",
    ],
    "AFTERIMAGE_CARD": ["play_card own block self combat"],
    "ACROBATICS": [
        "play always draw self instant",
        "play selected discard hand instant",
    ],
    "PREPARED": ["play always draw self instant", "play selected discard hand instant"],
    "CALCULATED_GAMBLE": [
        "play all discard hand instant",
        "play per_discard draw self instant",
    ],
    "BACKFLIP": ["play always block self instant", "play always draw self instant"],
    "FOOTWORK": ["play always dexterity self combat"],
    "SKEWER": ["play energy_x multi_hit enemy instant"],
    "PREDATOR": ["play always draw self next_turn"],
}
FIELDS = ("when", "condition", "op", "object", "duration")


def rules_for(kind, key, upgraded):
    if kind == "power":
        key = key + "_CARD" if key + "_CARD" in MANUAL else key
    if kind not in ("power", "card", "relic"):
        return []
    out = []
    for raw in MANUAL.get(key, []):
        items = raw.split()
        assert len(items) in (5, 6)
        if items[1] == ("base" if upgraded else "up"):
            continue
        if kind == "power" and items[4] not in ("combat", "turn"):
            continue
        out.append((items[:5], float(items[5]) if len(items) == 6 else None))
    return out


def frozen_inputs():
    # Parse only the two tables needed by the stand-alone prediction benchmark.
    blob = Path("net.e2ew").read_bytes()
    from arena import NET_HASH

    if blob[:4] != b"E2EW" or hashlib.sha256(blob).hexdigest() != NET_HASH:
        raise ValueError("Expected frozen allchar release")
    end = 12 + int.from_bytes(blob[8:12], "little")
    h = json.loads(blob[12:end])
    vocab = "".join(f"{i}\t{k}\t{v}\n" for i, (k, v) in load_vocab().items())
    if hashlib.sha256(vocab.encode()).hexdigest() != h["vocab_sha256"]:
        raise ValueError("Vocabulary mismatch")

    def tensor(key):
        t = next(t for t in h["tensors"] if t["name"] == key)
        return np.frombuffer(
            blob, dtype="<f4", offset=end + t["offset"], count=np.prod(t["shape"])
        ).reshape(t["shape"])

    return h["game_version"], tensor("ids.weight"), tensor("prior")


def compile_rules(build, *, cross_version_probe=False):
    src = json.loads((DATA / "calls.json").read_text())
    if src["build"] != SOURCE_BUILD or (
        build != SOURCE_BUILD and not cross_version_probe
    ):
        raise ValueError(
            f"Rule source {src['build']} vs target {build}. Cross-version features are offline probes only."
        )
    vocab = load_vocab()
    assert set(MANUAL) <= {key for _, key in vocab.values()}
    rows = {}
    for idx, (kind, key) in vocab.items():
        if kind not in ("power", "card", "relic"):
            continue
        for up in (False, True):
            parts = []
            calls = src["calls"].get(str(idx))
            if calls:
                parts.append({"possible/" + op: 1.0 for op in calls})
            for attrs, amount in rules_for(kind, key, up):
                item = {
                    field + "/" + x: 1.0 for field, x in zip(FIELDS, attrs, strict=True)
                }
                if amount is not None:
                    item["amount"] = amount
                    item["has_amount"] = 1.0
                parts.append(item)
            rows[idx, up] = parts
    cols = sorted({f for entries in rows.values() for entry in entries for f in entry})
    index = {f: i for i, f in enumerate(cols)}
    table = np.zeros(
        (4096, 2, max(map(len, rows.values())), len(cols)), dtype=np.float32
    )
    for (idx, up), entries in rows.items():
        for i, item in enumerate(entries):
            for f, val in item.items():
                table[idx, int(up), i, index[f]] = val
    return table, cols
