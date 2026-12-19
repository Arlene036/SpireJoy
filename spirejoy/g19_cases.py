"""Post-evaluation replay of every one- or two-pick entry in the reporting panel."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g18_cases as audit
from g5_evidence import selected
from g19_run import ACTORS, FOLDER, OUT, ROLES, TEST, read, write


def main():
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    results = []
    report = json.loads(Path("results/graph19.json").read_text())
    for h in ROLES:
        picks = report["cells"]["guide"][h]["picks"]
        expected = Counter({k: picks[k][0] for k in ref[h] if 0 < picks[k][0] <= 2})
        if not expected:
            continue
        seen = Counter()
        for seed in TEST:
            (g,) = read(FOLDER / "guide" / f"{h}-{seed}.gz")
            for j, menu in enumerate(g["picks"]):
                name = selected(menu)
                if name not in expected:
                    continue
                seen[name] += 1
                r = audit.describe(h, seed, g, j, name)
                results.append(r)
                print(name, seed, r["won"], len(r["bosses"]), flush=True)
        if seen != expected:
            raise ValueError("missing rare draft")
    write(OUT / "cases.json", results)
    text = (
        audit.render(results)
        .replace("只在奖励菜单抓过一次", "只在奖励菜单抓过一两次")
        .replace("只抓了一次", "只抓了一两次")
    )
    (OUT / "cases.md").write_text(text)
    write(
        Path("results/graph19-cases.json"),
        [
            {
                "name": r["card"],
                "hero": r["hero"],
                "won": r["won"],
                "changed": r["reward_menus"][0]["off"]
                != r["reward_menus"][0]["choice"],
                "floor": r["reward_menus"][0]["floor"],
                "bosses": [
                    {k: len(v) if isinstance(v, list) else v for k, v in b.items()}
                    for b in r["bosses"]
                ],
            }
            for r in results
        ],
    )


if __name__ == "__main__":
    if not audit.EXE.exists():
        audit.build()
    with patch.multiple(audit, ACTORS=ACTORS, FOLDER=FOLDER):
        main()
