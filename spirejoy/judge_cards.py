"""Render terminal receipts from the independent evaluator. Local use only."""

import argparse
import json
from pathlib import Path

from joyrm.guard import audit as guard_audit
from joyrm.review import audit
from joyrm.revisit import audit as revisit_audit
from judge_views import version
from v2_blind import LABELS, name
from v9_collect import ROLES, read


def describe(game, model):
    receipt = model.evaluate(game)
    if receipt.get("version") == "JoyRM/3" and game["won"]:
        receipt["protection"] = guard_audit(game, receipt)
        receipt["delayed"] = [
            {**p, "result": name(p["result"]), "anchor": name(p["anchor"])}
            for p in revisit_audit(game, receipt)
        ]
    pile = game["deck"]
    cards = []
    report = audit(model, game, receipt)
    for after in report["without_one"]:
        key, upgrade = after["removed"]
        copies = after["copies"]
        cards.append(
            [
                name(key) + ("+" if upgrade else ""),
                copies,
                after["build"],
                after["strongest"],
            ]
        )
    if "alignment" in report:
        receipt["alignment"] = report["alignment"]
    logs = list(game["bosses"].values())
    for fight, log in zip(receipt["fights"], logs, strict=True):
        key = log["boss"]
        fight["title"] = LABELS["encounter"].get(key + ".title", key)
        fight["links"] = [[name(a), name(b), v] for a, b, v in fight["links"]]
    for theme, profile in receipt["profiles"].items():
        anchor = profile["anchor"]
        profile["seen"] = report["profiles"][theme]["anchor_fights"]
        profile["together"] = report["profiles"][theme]["all_roles_fights"]
        profile["anchor"] = name(anchor)
        profile["partners"] = {
            role: [name(k) + (f" ×{v}" if v > 1 else "") for k, v in partners.items()]
            for role, partners in profile["partners"].items()
        }
    for m in receipt.get("matches", []):
        m["anchor"] = name(m["anchor"])
        for b, proofs in zip(logs, m["proofs"], strict=True):
            for row in proofs:
                row["partner"] = name(row["partner"])
                row["result"] = name(b["events"][row["result_play"]][1][3][2])
                row["also"] = [
                    name(b["events"][j][1][3][2]) for j in row["additional_plays"]
                ]
    return dict(
        receipt, cards=cards, won=game["won"], floor=game["floor"], size=len(pile)
    )


def generate(label="judge"):
    trial, _, cls, number = version(label)
    model = cls()
    DEV, NAMES, POLICIES, ROOT, verify = (
        trial.DEV,
        trial.NAMES,
        trial.POLICIES,
        trial.ROOT,
        trial.verify,
    )
    data = {
        "version": number,
        "primary": label,
        "trained": [label, "recur"] if label == "canopy" else [label],
        "games": {},
        "ids": list(DEV),
        "labels": {},
    }
    for tag in reversed(POLICIES):
        folder, _ = verify(tag)
        data["labels"][tag] = NAMES["rules" if tag == label else tag]
        data["games"][tag] = {
            r: [describe(read(folder / f"{r}-{s}.gz")[0], model) for s in DEV]
            for r in ROLES
        }
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(
        data, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (ROOT / "rewards.html").write_text(template.replace("{{payload}}", payload))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "label",
        nargs="?",
        choices=["judge", "proof", "recur", "canopy"],
        default="judge",
    )
    generate(cli.parse_args().label)
