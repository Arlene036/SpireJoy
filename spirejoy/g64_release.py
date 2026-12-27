"""Verify the post-test bundle and replay each held-out first opening after extraction."""

import json
from pathlib import Path

import g64_eval
from g54_release import archive
from g64_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 64 · 离线试跑

适用于 Apple Silicon 的 macOS。在解压目录内运行。无需安装游戏插件。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 169100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 169100000 --model win
uv run --no-project python play.py Silent 169100000 --model plain
~~~

full 用双阶段奖励、两回合试算、抓牌温度 3，win 的奖励只有通关。plain 在双阶段训练中改用一回合试算，unit 保留两回合，抓牌温度降为 1。cold 和 warm 在评测时互换 full 和 unit 的抓牌温度。off 和 boost 分别关掉图谱和将图谱系数放大四倍，沿用 full 权重。base 为本轮追加训练前的两阶段模型。

所有评测从第一层开始。complete_j 仅为规则代理。--trace 可选，文件名需未被占用。这是研究模型，未接入游戏。
"""


def main():
    main = json.loads(Path("results/graph64.json").read_text())
    files = {
        k: Path(f"results/graph64-{k}.json")
        for k in (
            "validate",
            "breakdown",
            "context",
            "wins",
            "case",
            "reset",
            "pilot",
            "followup",
            "replay",
            "execution",
            "search",
            "transfer",
            "pretrain",
            "picks",
        )
    }
    r = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        main["files"] != r["wins"]["files"]
        or r["breakdown"]["audit"] != main["audit"]
        or r["breakdown"]["code"] != digest(Path("g64_breakdown.py"))
        or any(
            digest(files[k]) != main[ref]
            for k, ref in (
                ("reset", "reset"),
                ("pilot", "pilot"),
                ("validate", "validation"),
            )
        )
        or r["context"]["source"] != digest(Path("knowledge/graph.json"))
        or any(main["files"][k] != a["source"] for k, a in r["case"].items())
        or any(
            main["files"][k] != v
            for t in ("context", "execution")
            for k, v in r[t]["files"].items()
        )
        or any(
            r[k][v] != digest(Path(f"g64_{k}.py"))
            for k, v in (
                ("reset", "code"),
                ("followup", "code"),
                ("replay", "source"),
                ("wins", "source"),
                ("execution", "source"),
                ("search", "source"),
            )
        )
        or r["replay"]["plan"] != r["reset"]["schedule"]
        or r["followup"]["reference"] != digest(Path("results/graph62-followup.json"))
        or any(
            row["model"] != r["validate"][k]["model"]
            for k, row in r["followup"]["arms"].items()
        )
        or any(
            v["model"] != r["validate"]["full"]["model"]
            for v in r["followup"]["held_full"].values()
        )
        or any(main["files"][k] != v for k, v in r["picks"]["files"].items())
        or r["picks"]["source"] != digest(Path("g64_picks.py"))
        or r["picks"]["panel"] != digest(Path("results/graph15.json"))
        or r["pretrain"]["prefix"] != r["transfer"]["weights"]["pre"]
        or r["transfer"]["weights"]["full"] != r["validate"]["full"]["model"]
        or r["transfer"]["panel"]
        != json.loads(Path("results/graph64-audit.json").read_text())["panel"]
        or any(
            r[name][field] != digest(Path("g64_" + name + ".py"))
            for name, field in (("transfer", "source"), ("pretrain", "code"))
        )
        or r["search"]["execution"] != digest(files["execution"])
        or main["source"] != digest(Path("g64_report.py"))
    ):
        raise ValueError("inconsistent evaluation or model evidence")
    archive(g64_eval, 64, GUIDE, [*map(str, files.values()), "GRAPH64.md"], binary=BIN)


if __name__ == "__main__":
    main()
