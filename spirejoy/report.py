"""Audit greedy actions and export the paired study. Does not run new games."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

from arena import CHARS, TEST
from metrics import measure
from policy import options, pick, top_two
from study import MODELS, MODES, adapter

NAMES = {
    "teacher": "原版",
    "joint": "联合策略",
    "strong": "联合策略 ×2",
    "warm": "联合策略（仅预训练）",
    "cb4": "独立 4 概念",
    "cb8": "独立 8 概念",
}
CN = {"Ironclad": "战士", "Silent": "猎人"}


def ratio(x, n):
    return f"{x}/{n} ({x / n:.1%})" if n else "—"


def ci(x, n):
    if not n:
        return "—"
    z = 1.96
    center = (x + z * z / 2) / (n + z * z)
    radius = z * math.sqrt(x * (1 - x / n) + z * z / 4) / (n + z * z)
    return f"{max(0, center - radius):.0%}–{min(1, center + radius):.0%}"


def audit(char, mode):
    key = {"joint": "rl1", "strong": "rl1", "warm": "cb8"}.get(mode, mode)
    w = json.loads((MODELS / f"{key}.json").read_text()) if mode != "teacher" else {}
    stamp = adapter(w, mode)[1] if w else ""
    for seed in TEST:
        d = json.loads(Path(f"runs/{mode}/{char}-{seed}.json").read_text())
        assert d["outcome"] in ("won", "lost") and not d["error"]
        assert (char, seed, mode, stamp) == (
            d["char"],
            d["seed"],
            d["mode"],
            d["stamp"],
        )
        for p in d["picks"]:
            expected = pick(w[char], p, mode, None) if w else p["teacher"]
            assert p["selected"] == expected
            if mode in ("warm", "joint", "strong"):
                assert expected in top_two(p)
        a = measure(d)
        yield {
            "character": char,
            "mode": mode,
            "seed": seed,
            "win": int(d["outcome"] == "won"),
            "fun": int(a["fun"]),
            "tags": ",".join(a["tags"]) if a["fun"] else "",
            "peak": a["peak"],
            "burst": a["burst"],
            "chain": a["chain"],
            "loop": a["loop"],
            "fast": int(a["fast"]),
            "burn": int(a["burn"]),
            "picks": len(d["picks"]),
            "changed": sum(p["selected"] != p["teacher"] for p in d["picks"]),
            "skip": sum(options(p)[p["selected"]] == "SKIP" for p in d["picks"]),
        }


def report():
    rows = []
    lines = [
        "# SpireJoy · A10 配对试验",
        "",
        "标准单人，模拟器 v0.111.0。每角色每策略 20 个相同的留出种子。区间为 Wilson 95% 区间。爽胜指通关且触发至少一项预设的 Boss 战指标，未经真人确认。",
        "",
        "| 角色 | 策略 | 胜率 | 胜率区间 | 爽胜 / 胜场 | 爽胜 / 总局 | 爽胜率区间（总局） | 改选率 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    paired = []
    counts = []
    for c in CHARS:
        table = {}
        for m in MODES:
            ds = list(audit(c, m))
            table[m] = ds
            rows.extend(ds)
            n = len(ds)
            w = sum(d["win"] for d in ds)
            f = sum(d["fun"] for d in ds)
            r = sum(d["changed"] for d in ds) / sum(d["picks"] for d in ds)
            lines.append(
                f"|{CN[c]}|{NAMES[m]}|{ratio(w, n)}|{ci(w, n)}|{ratio(f, w)}|{ratio(f, n)}|{ci(f, n)}|{r:.1%}|"
            )
            hits = Counter(k for d in ds if d["fun"] for k in d["tags"].split(","))
            counts.append(
                "|"
                + "|".join(
                    [CN[c], NAMES[m]]
                    + [str(hits[t]) for t in ("爆发", "烧牌运转", "长连打", "速杀")]
                )
                + "|"
            )
        for a, b in [
            ("teacher", "joint"),
            ("warm", "joint"),
            ("joint", "strong"),
            ("cb4", "cb8"),
        ]:
            changes = []
            for k in ["win", "fun"]:
                diff = [y[k] - x[k] for x, y in zip(table[a], table[b], strict=True)]
                changes.append(f"+{diff.count(1)} / −{diff.count(-1)}")
            paired.append(
                f"|{CN[c]}|{NAMES[a]} → {NAMES[b]}|{changes[0]}|{changes[1]}|"
            )
    lines += (
        [
            "",
            "改选率指本策略走到的抓牌状态中，与原模型当场首选不同的比例。各策略可能走到不同房间。",
            "",
            "## 配对变化",
            "",
            "每格分别列出由否变是和由是变否的种子数。",
            "",
            "|角色|比较方向|通关|爽胜|",
            "|---|---|---|---|",
        ]
        + paired
        + [
            "",
            "## 爽胜分项",
            "",
            "同一局可触发多项。",
            "",
            "|角色|策略|爆发|烧牌运转|长连打|速杀|",
            "|---|---|---|---|---|---|",
        ]
        + counts
        + [
            "",
            "每个角色变动一局即改变总胜率 5 个百分点。该样本用于探索，无法证明策略优越或真人更喜欢。详见[试验设计](README.md)与[每局数据](evaluation.csv)。",
        ]
    )
    Path("RESULTS.md").write_text("\n".join(lines) + "\n")
    with open("evaluation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    report()
