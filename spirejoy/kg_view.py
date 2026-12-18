"""Export the fixed-menu audit locally. No settings affect a live policy."""

import json
from pathlib import Path

from kg_fit import parent
from kg_monitor import instruments
from kg_panel import fixed
from kg_run import GRAPH, ROLES, ROOT, inputs
from switch_review import display_menu


def explain(ordered, options, scores, info):
    g = inputs()
    known = list(dict.fromkeys(name for name in ordered if name in g["sources"]))
    explanations = []
    for (kind, vid), score in zip(options, scores, strict=True):
        target = g["targets"].get(str(vid)) if kind == 17 else None
        matches = []
        total = 0
        for i, source in enumerate(known):
            node = info[source.removesuffix("_CARD")]
            w = 1 if not i else 0.95 if i == len(known) - 1 else 0.65
            for entry, group in zip(node["groups"], g["sources"][source], strict=True):
                if target not in group:
                    continue
                count = sum(c in group for c in ordered)
                delta = w / (1 + count)
                total = 1 - (1 - total) * (1 - delta)
                matches.append([node["name"], entry["need"], count, w])
        if abs(total - score) > 1e-6:
            raise ValueError("mismatched explanation")
        explanations.append(matches)
    return explanations


def page():
    import torch

    from v8_model import N

    scores, idx, _, _, _ = instruments()
    net = parent()
    actors = []
    for name in ("plain", "guided", "strong", "ranked"):
        net.load_state_dict(
            torch.load(ROOT / name / "joint.pt", weights_only=True, map_location="cpu")[
                "model"
            ]
        )
        actors.append(scores(net))
    info = {v["id"]: v for v in json.loads(GRAPH.read_text())["nodes"]}
    data = []
    for i, (h, _, floor, r, ordered, k) in enumerate(fixed()):
        deck, relics, offers = display_menu(r, N.C)
        if sum(deck.values()) != len(ordered):
            raise ValueError(("lost cards", i, len(ordered), sum(deck.values())))
        data.append(
            [
                ROLES.index(h),
                r["act"],
                floor,
                list(deck.items()),
                relics,
                offers,
                k.tolist(),
                [z[i].tolist() for z in actors],
                explain(ordered, r["opts"], k, info),
            ]
        )
    config = json.loads((ROOT / "strong/summary.json").read_text())
    for h in ROLES:
        if (
            int((actors[0][idx[h]].argmax(1) != actors[2][idx[h]].argmax(1)).sum())
            != config["change"]["plain"][h]["different"]
        ):
            raise ValueError("disjoint choices")
    (ROOT / "panel.json").write_text(json.dumps(data, allow_nan=False))
    template = Path("knowledge/menus.html").read_text()
    rendered = template.replace(
        "__DATA__",
        json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"),
    )
    (ROOT / "menus.html").write_text(rendered)
    print(len(data))


if __name__ == "__main__":
    page()
