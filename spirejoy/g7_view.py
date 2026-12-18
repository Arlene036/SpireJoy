"""Local decision browser over 941 paired public states. No outcome or preference input."""

import json
from pathlib import Path

import numpy as np

from g6_run import graph
from g7_controls import OUT
from kg_panel import fixed
from kg_run import GRAPH, ROLES
from kg_view import explain
from switch_review import display_menu


def page(folder=OUT, template="knowledge/compare7.html", *, extra=True):
    from v8_model import N

    table = dict(np.load(folder / "fixed.npz"))
    if extra:
        table.update(np.load(folder / "extra.npz"))
    info = {x["id"]: x for x in json.loads(GRAPH.read_text())["nodes"]}
    links = graph()
    rows = []
    for i, (h, s, f, r, order, original) in enumerate(fixed()):
        deck, relics, offers = display_menu(r, N.C)
        if sum(deck.values()) != len(order):
            raise ValueError("deck size")
        supported = []
        for k, v in r["opts"]:
            key = links["targets"].get(str(v)) if k == 17 else None
            needs = []
            if key and key in links["sources"]:
                for node, g in zip(
                    info[key.removesuffix("_CARD")]["groups"],
                    links["sources"][key],
                    strict=True,
                ):
                    if g:
                        hits = [
                            info[t.removesuffix("_CARD")]["name"]
                            for t in order
                            if t in g
                        ]
                        needs.append([node["need"], hits])
            supported.append(needs)
        rows.append(
            {
                "n": i + 1,
                "hero": ROLES.index(h),
                "seed": s,
                "act": r["act"],
                "floor": f,
                "deck": list(deck.items()),
                "relics": relics,
                "offers": offers,
                "fromDeck": explain(order, r["opts"], original, info),
                "toDeck": supported,
                "actors": {k: table[k][i].tolist() for k in table},
            }
        )
    html = (
        Path("knowledge/menus.html").read_text().split("</style>")[0]
        + Path(template).read_text()
    )
    (folder / "menus.html").write_text(
        html.replace(
            "__DATA__",
            json.dumps(rows, allow_nan=False, ensure_ascii=False).replace(
                "<", r"\u003c"
            ),
        )
    )
    print(len(rows))


if __name__ == "__main__":
    page()
