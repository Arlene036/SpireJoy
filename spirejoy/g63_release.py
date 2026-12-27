"""Verify the post-test bundle and replay each held-out first opening after extraction."""

import json
from pathlib import Path

import g63_eval
from g54_release import archive
from g63_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 63 · 离线试跑

适用于 Apple Silicon 的 macOS。在解压目录内运行。无需安装游戏插件。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 167100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 167100000 --model win2
uv run --no-project python play.py Silent 167100000 --model long
~~~

full 是两阶段训练、两回合试算加均匀分叉辅助项，long 去掉辅助项。wide 和 short 分别将上述两组改为一回合试算。win2 和 win 是各自匹配 full 和 short 的纯胜负对照。base 是两阶段追加训练前的检查点。off 和 boost 沿用 full 权重，分别关掉图谱和把系数放大到四倍。

所有评测从第一层开始。complete_j 仅为规则代理。--trace 可选，文件名需未被占用。这是研究模型，未接入游戏。
"""


def main():
    main = json.loads(Path("results/graph63.json").read_text())
    files = {
        k: Path(f"results/graph63-{k}.json")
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
        )
    }
    r = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        main["files"] != r["wins"]["files"]
        or r["breakdown"]["audit"] != main["audit"]
        or r["breakdown"]["code"] != digest(Path("g63_breakdown.py"))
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
            r[k][v] != digest(Path(f"g63_{k}.py"))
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
            v["model"] != r["followup"]["arms"][k]["model"]
            for group in ("swapped", "two_by_one", "four_by_two")
            for k, v in r["followup"][group].items()
        )
        or r["search"]["execution"] != digest(files["execution"])
        or main["source"] != digest(Path("g63_report.py"))
    ):
        raise ValueError("inconsistent evaluation or model evidence")
    archive(g63_eval, 63, GUIDE, [*map(str, files.values()), "GRAPH63.md"], binary=BIN)


if __name__ == "__main__":
    main()
