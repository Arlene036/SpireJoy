"""Show the actual physical instances and turns behind the terminal score."""

import argparse
from pathlib import Path

from accord_review import mark, menus
from cascade_review import generate
from reprise_reward import Reprise, fight, normalize, observe
from reprise_trial import DEV, POLICIES, ROOT, actors
from v2_blind import name


def explain(boss):
    detail = {}
    _, stats = fight(boss, detail=detail)
    names = {e[1]: name(e[2]) for _, (*_, e) in boss["events"] if e[0] == "play"}
    items = []
    for kind, title in [("supply", "供给"), ("output", "输出")]:
        for uid, turns in sorted(detail[kind].items()):
            if len(turns) < 2:
                continue
            points = " · ".join(
                f"第 {t} 回合 {amount:.1f}" for t, amount in sorted(turns.items())
            )
            items.append(f"{title}　{names[uid]} #{uid}　{points}")
    if len(items) != stats["repeated_sources"] + stats["repeated_payoffs"]:
        raise ValueError("missing instance")
    return items


def annotate(r, g, role):
    r["reprise"] = round(normalize(observe(g)[0], Reprise(role).q), 5)
    if g["won"]:
        r["loops"] = [explain(g["bosses"][k]) for k in sorted(g["bosses"], key=int)]


def show(report, *, stored=None):
    def screens(results):
        if stored is not None:
            return stored
        from reprise_fit import training

        return menus(results, training()[1:])

    generate(
        report,
        root=ROOT,
        labels=POLICIES,
        starts=DEV,
        actor_fn=actors,
        arm="reprise",
        menu_fn=screens,
        mark=mark,
        extra=annotate,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--report", type=Path, default=Path("results/reprise.json"))
    show(cli.parse_args().report)
