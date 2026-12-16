"""Extract candidate effect primitives from a local assembly. Store no game text or IL.

Run with uv run --with dnfile --with dncil python extract_effects.py [path/to/sts2.dll].
These are possible command calls, not unconditional effects. Never use for legality.
"""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import dnfile
from dncil.cil.body.reader import read_method_body_from_bytes
from dncil.clr.token import Token

from effect_rules import DATA, load_vocab

COMMANDS = {
    "DamageCmd.Attack": "attack",
    "AttackCommand.WithHitCount": "repeat_hits",
    "AttackCommand.TargetingAllOpponents": "aoe",
    "CreatureCmd.GainBlock": "block",
    "CreatureCmd.Damage": "direct_damage",
    "PlayerCmd.GainEnergy": "energy",
    "CardCmd.Exhaust": "exhaust",
    "CardCmd.Discard": "discard",
    "CardCmd.DiscardAndDraw": "discard_redraw",
    "CardPileCmd.Draw": "draw",
    "Shiv.CreateInHand": "create_shiv",
    "CardModel.CreateClone": "copy",
    "CardPileCmd.AddGeneratedCardToCombat": "generate",
    "CardPileCmd.AddGeneratedCardsToCombat": "generate",
    "CardCmd.Enchant": "enchant",
    "CardSelectCmd.FromHand": "hand_choice",
    "CardSelectCmd.FromHandForDiscard": "discard_choice",
    "CardCmd.Upgrade": "upgrade",
    "PowerCmd.Apply": "apply_power",
    "PowerCmd.Remove": "remove_power",
    "CreatureCmd.Heal": "heal",
    "CardModel.ResolveEnergyXValue": "spend_x",
}


def extract(dll):
    pe = dnfile.dnPE(str(dll), clr_lazy_load=True)
    t = pe.net.mdtables
    owners = {
        m.row_index: str(c.TypeName) for c in t.TypeDef.rows for m in c.MethodList
    }
    nested = defaultdict(list)
    for n in t.NestedClass.rows:
        nested[n.EnclosingClass.row_index].append(n.NestedClass.row_index)

    def command(op):
        if not isinstance(op, Token) or op.table not in (6, 10, 43):
            return None
        obj = t.tables[op.table].get_with_row_index(op.rid)
        if op.table == 43:
            idx = obj.Method.row_index
            obj = obj.Method.row
        else:
            idx = op.rid
        owner = (
            str(getattr(obj.Class.row, "TypeName", ""))
            if hasattr(obj, "Class")
            else owners.get(idx, "")
        )
        return COMMANDS.get(f"{owner}.{obj.Name}")

    entities = {}
    for i, c in enumerate(t.TypeDef.rows, 1):
        ns = str(c.TypeNamespace)
        if ns not in {
            "MegaCrit.Sts2.Core.Models.Cards",
            "MegaCrit.Sts2.Core.Models.Powers",
            "MegaCrit.Sts2.Core.Models.Relics",
        }:
            continue
        kind = ns.split(".")[-1][:-1].lower()
        raw = str(c.TypeName)
        name = raw.removesuffix("Power") if kind == "power" else raw
        ops = set()
        for j in [i] + nested[i]:
            typ = t.TypeDef.rows[j - 1]
            for m in typ.MethodList:
                method = m.row
                if not method.Rva:
                    continue
                # Only runtime methods. Do not infer effects from descriptions or upgrade previews.
                src = (
                    str(typ.TypeName)
                    if str(method.Name) == "MoveNext"
                    else str(method.Name)
                )
                src = src.removeprefix("<").split(">")[0]
                if not src.startswith(
                    ("OnPlay", "Before", "After", "OnDiscard", "OnExhaust", "OnDraw")
                ):
                    continue
                body = read_method_body_from_bytes(pe.get_data(method.Rva, 65536))
                for ins in body.instructions:
                    if ins.opcode.name not in ("call", "callvirt"):
                        continue
                    op = command(ins.operand)
                    if op:
                        ops.add(op)
        entities[kind, name.upper()] = sorted(ops)
    mapped = {}
    for i, (kind, key) in load_vocab().items():
        if kind not in ("card", "power", "relic"):
            continue
        name = key.removesuffix("_CARD").replace("_", "")
        if (kind, name) in entities:
            mapped[str(i)] = entities[kind, name]
    release = json.loads((dll.parent.parent / "release_info.json").read_text())
    return {
        "build": release["version"],
        "sha256": hashlib.sha256(dll.read_bytes()).hexdigest(),
        "calls": mapped,
    }


if __name__ == "__main__":
    dll = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path.home()
        / "Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64/sts2.dll"
    )
    data = extract(dll)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "calls.json").write_text(json.dumps(data, sort_keys=True))
    print(
        data["build"], len(data["calls"]), sum(bool(v) for v in data["calls"].values())
    )
