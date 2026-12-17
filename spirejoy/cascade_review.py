"""Offline inspection, including per-turn counts for the training score."""

import argparse
import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

from cascade_reward import Cascade, normalize, observe, transfers
from cascade_trial import DEV, POLICIES, ROOT, actors
from compass_data import extension
from switch_review import comparison, write_review
from tempo_data import paths
from tempo_review import all_menus
from tempo_reward import Tempo
from v2_blind import name
from v9_collect import ROLES
from v9_score import raw


def generate(
    report_path=Path("results/cascade.json"),
    *,
    root=ROOT,
    labels=POLICIES,
    starts=DEV,
    actor_fn=actors,
    arm="cascade",
    menu_fn=None,
    mark=None,
    extra=None,
):
    rules = {k: Cascade(k) for k in ROLES}
    report = json.loads(report_path.read_text())

    def annotate(r, g, role):
        enrich(r, g, role)
        if extra is not None:
            extra(r, g, role)

    def enrich(r, g, role):
        r["chain"] = True
        r["engine"] = 0
        if not g["won"]:
            return

        for entry, key in zip(r["battles"], sorted(g["bosses"], key=int), strict=True):
            b = g["bosses"][key]
            events = b["events"]
            graph = raw(b, k=max(1, max(row[0] for _, row in events)), detail=True)
            links, refresh = transfers(events, graph)
            counts = defaultdict(set)
            for i, node, _ in graph["ledger"]:
                t = events[i][1][0]
                if events[i][1][3][0] == "hit" and events[node][1][0] == t:
                    counts[t].update(links[node])
            entry.append(
                {
                    t: [
                        ("弃后自动" if refresh[node] == "auto" else "额外抽到")
                        + " · "
                        + name(events[node][1][3][2])
                        + " #"
                        + str(graph["nodes"][node])
                        for node in sorted(x)
                    ]
                    for t, x in counts.items()
                    if x
                }
            )
            if mark is not None:
                entry.append(mark(b))
        score, stats = observe(g)
        if sum(len(ids) for a in r["battles"] for ids in a[2].values()) != stats.get(
            "productive", 0
        ):
            raise ValueError("incorrect turn summary")
        r["engine"] = round(normalize(score, rules[role].q), 5)

    data = comparison(
        root, labels, starts, actor_fn, report, detailed=True, annotate=annotate
    )
    sources = chain(
        paths(), (("extension", role, s, path) for role, s, _, path in extension())
    )
    data["menus"] = (
        menu_fn(report)
        if menu_fn
        else all_menus(
            report,
            {k: Tempo(k) for k in ROLES},
            sources=sources,
            arm="cascade",
            extra=("Cascade 回报", rules),
        )
    )
    write_review(data, root, arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--report", type=Path, default=Path("results/cascade.json"))
    generate(cli.parse_args().report)
