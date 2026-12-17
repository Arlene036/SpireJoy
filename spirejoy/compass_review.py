"""Private side-by-side comparison of the trained policies and every fork."""

import argparse
import json
from itertools import chain
from pathlib import Path

from compass_data import extension
from compass_trial import DEV, POLICIES, ROOT, actors
from switch_review import comparison, write_review
from tempo_data import paths
from tempo_review import all_menus
from tempo_reward import Tempo, normalize, observe
from v9_collect import ROLES


def generate(report_path=Path("results/compass.json")):
    rules = {k: Tempo(k) for k in ROLES}
    report = json.loads(report_path.read_text())
    data = comparison(
        ROOT,
        POLICIES,
        DEV,
        actors,
        report,
        detailed=True,
        engine=lambda g, role: normalize(observe(g)[0], rules[role].q),
    )
    sources = chain(
        paths(), (("extension", role, s, path) for role, s, _, path in extension())
    )
    data["menus"] = all_menus(report, rules, sources=sources, arm="rules")
    write_review(data, ROOT, "compass")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--report", type=Path, default=Path("results/compass.json"))
    generate(cli.parse_args().report)
