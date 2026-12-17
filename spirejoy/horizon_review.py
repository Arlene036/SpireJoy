"""Local, offline comparison of autonomous play. No feedback or event logs go online."""

import json
from pathlib import Path

from horizon_collect import ROOT
from horizon_fit import ARMS
from horizon_reward import engine, repeated, split
from horizon_trial import BASES, DEV, validate
from pulse_reward import Pulse
from switch_review import describe
from v2_blind import LABELS
from v9_collect import ROLES, digest
from vector_report import games


def story(g, role):
    data = describe(g, Pulse(role), detailed=True)
    if "suffix" in g and g["won"]:
        prefix, _ = split(g)
        scores = [engine(b) for b in prefix]
        data["prior"] = [
            [LABELS["encounter"].get(b["boss"] + ".title", b["boss"]), round(score, 5)]
            for b, score in zip(prefix, scores, strict=True)
        ]
        data["repeat_score"] = round(repeated(scores), 6)
    return data


def generate(
    *,
    root=ROOT,
    seeds=DEV,
    policies=(*BASES, *ARMS),
    verify=validate,
    describe_game=story,
    template=None,
):
    report = json.loads((root / "report.json").read_text())
    groups = {}
    for label in policies:
        folder, files = verify(label)
        if report["actors"][label] != list(map(digest, files)):
            raise ValueError("evaluation policies changed")
        groups[label] = {}
        for role in ROLES:
            runs = [describe_game(g, role) for g in games(folder, role, seeds)]
            meta = report["roles"][role]["policies"][label]
            if (
                len(runs),
                sum(g["won"] for g in runs),
                sum(g["high"] for g in runs),
            ) != (len(seeds), meta["wins"], meta["high"]):
                raise ValueError("review differs from report")
            groups[label][role] = runs
    payload = json.dumps(
        {"games": groups, "seeds": list(seeds)},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    if template is None:
        template = Path("horizon_review.html").read_text()
    (root / "review.html").write_text(template.replace("__GAMES__", payload))


if __name__ == "__main__":
    generate()
