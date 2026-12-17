"""Offline audit of autonomous outcomes and every matched menu."""

import json

from accord_review import columns, mark
from cascade_review import generate
from duet_reward import Duet, evidence
from duet_trial import DEV, POLICIES, ROOT, actors
from orbit_review import explain as previous
from switch_review import display_menu
from v9_collect import ROLES, digest, read


def save_menus(keys, base, pooled, info, *, root=ROOT):
    from v8_model import N

    data = {k: [] for k in ROLES}
    for (p, i), (k, act, _, row, grid, opts), m in zip(keys, base, pooled, strict=True):
        deck, relics, offers = display_menu(row, N.C)
        if len(opts) != len(offers):
            raise ValueError("missing action")
        (floor,) = [f for _, f, _, _, j in read(p)[0]["picks"] if j == i]
        y = m[4]
        if len(y) == 3:
            if len(grid) != 1:
                raise ValueError("wrong base")
            names, streams = [], []
            for label, part in zip(
                ("A", "Orbit 构筑 · 纯胜负战斗", "Orbit 构筑 · Orbit 战斗", "三组均值"),
                (y[:1], y[1:2], y[2:], y),
                strict=True,
            ):
                labels, values = columns(part, part)
                names.extend(x.replace("A ·", label + " ·") for x in labels)
                streams.extend(values)
        else:
            names, streams = columns(grid, y)
        data[k].append(
            {
                "seed": int(p.stem.split("-")[1]),
                "act": act,
                "floor": floor,
                "offers": offers,
                "relics": relics,
                "cards": list(deck.items()),
                "size": deck.total(),
                "streams": streams,
                "names": names,
            }
        )
    for rows in data.values():
        rows.sort(key=lambda m: (-len(m["streams"]), m["seed"], m["floor"]))
    (root / "screens.json").write_text(
        json.dumps({"data": data, "training": info}, allow_nan=False)
    )


def explain(r, g, role):
    previous(r, g, role)
    linked, stats = evidence(g)
    end = 0.2 * int(g["won"]) + 0.8 * Duet(role).target(g)
    detail = r["explanation"]
    if abs(end - (detail["terminal"] + 0.2 * (linked - r["reprise"]))) > 1.2e-5:
        raise ValueError("inconsistent resource score")
    detail.update(
        terminal=round(end, 5),
        linked=round(linked, 5),
        link_damage=stats["linked"],
        total=stats["total"],
    )


def stored(report, *, root=ROOT, label="duet"):
    p = root / "screens.json"
    if digest(p) != report["screens"]:
        raise ValueError("unmatched menus")
    data = json.loads(p.read_text())
    if data["training"] != report["training"][label]["training"]:
        raise ValueError("wrong training inputs")
    return data["data"]


if __name__ == "__main__":
    generate(
        ROOT / "report.json",
        root=ROOT,
        labels=POLICIES,
        starts=DEV,
        actor_fn=actors,
        arm="duet",
        menu_fn=stored,
        mark=mark,
        extra=explain,
    )
