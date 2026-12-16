"""Export aggregate pick counts on the paired A10 panels. No case identifiers."""

import csv
from pathlib import Path

from v2_env import ROLES, ROOT, load
from v2_report import name_for, summarize
from v3_data import TEST, D


def export(file, folders, seeds, label):
    root = Path("results")
    root.mkdir(exist_ok=True)
    with (root / file).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "角色",
                "名称",
                "ID",
                "V2出现",
                "V2抓取",
                "V2抓率",
                label + "出现",
                label + "抓取",
                label + "抓率",
            ]
        )
        for c in ROLES:
            stats = []
            for folder in folders:
                _, offers, picks, _ = summarize(
                    [load(folder / f"{c}-{s}.gz") for s in seeds]
                )
                stats.append((offers, picks))
            for k in sorted(stats[0][0].keys() | stats[1][0].keys()):
                row = [c, "跳过" if k == "other_18" else name_for(k), k]
                for counts, chosen in stats:
                    row.extend(
                        [
                            counts[k],
                            chosen[k],
                            round(chosen[k] / counts[k], 5) if counts[k] else "",
                        ]
                    )
                w.writerow(row)
    (root / "v2-picks.csv").write_text(
        (ROOT / "test-blend.csv")
        .read_text()
        .replace("other_18,other_18,", "跳过,other_18,")
    )


if __name__ == "__main__":
    export("v3-picks.csv", (ROOT / "test_blend", D / "credit/test"), TEST, "V3检索版")
    if (D / "upside-confirm.json").exists():
        from v3_confirm import BASE, CAND, CONFIRM

        export("upside-picks.csv", (BASE, CAND), CONFIRM, "V3无检索上限版")
