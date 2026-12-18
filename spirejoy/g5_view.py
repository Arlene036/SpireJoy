"""Export an offline comparison with the original deck, relics and both directions."""

import json
from pathlib import Path

import numpy as np

from g5_probe import LABELS
from g5_run import OUT, inputs, offsets
from kg_panel import fixed
from kg_run import GRAPH, ROLES
from kg_view import explain
from switch_review import display_menu


def page():
    from v8_model import N

    graph = inputs()
    actors = {name: np.load(OUT / f"{name}.npy") for name in LABELS}
    nodes = {x["id"]: x for x in json.loads(GRAPH.read_text())["nodes"]}
    data = []
    for i, (h, s, floor, r, ordered, k) in enumerate(fixed()):
        deck, relics, options = display_menu(r, N.C)
        if sum(deck.values()) != len(ordered):
            raise ValueError("deck count")
        scale = 8 - 2 * r["act"]
        both = offsets(ordered, r["opts"], graph, r["act"], "both") / scale
        evidence = explain(ordered, r["opts"], k, nodes)
        matches = []
        for kind, v in r["opts"]:
            src = graph["targets"].get(str(v)) if kind == 17 else None
            group = []
            if src:
                node = nodes[src.removesuffix("_CARD")]
                for need, links in zip(
                    node["groups"], graph["sources"][src], strict=True
                ):
                    if not links:
                        continue
                    names = [
                        nodes[x.removesuffix("_CARD")]["name"]
                        for x in links
                        if x in ordered
                    ]
                    group.append([need["need"], names])
            matches.append(group)
        data.append(
            {
                "n": i + 1,
                "hero": ROLES.index(h),
                "seed": s,
                "act": r["act"],
                "floor": floor,
                "deck": list(deck.items()),
                "relics": relics,
                "offers": options,
                "both": both.tolist(),
                "forward": k.tolist(),
                "fromDeck": evidence,
                "toDeck": matches,
                "actors": {name: z[i].tolist() for name, z in actors.items()},
            }
        )
    html = (
        Path("knowledge/menus.html").read_text().split("</style>")[0]
        + Path("knowledge/compare5.html").read_text()
    )
    (OUT / "menus.html").write_text(
        html.replace(
            "__DATA__",
            json.dumps(data, ensure_ascii=False, allow_nan=False).replace(
                "<", r"\u003c"
            ),
        )
    )
    print(len(data))


if __name__ == "__main__":
    page()
