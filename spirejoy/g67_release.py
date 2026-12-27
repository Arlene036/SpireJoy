"""Verify and package the matched actors for offline replay only."""

import json
from pathlib import Path

import g67_eval
from g54_release import archive
from g64_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 67 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在目录内运行，默认不连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 175100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 175100000 --model joint
uv run --no-project python play.py Silent 175100000 --model win
~~~

full 先只奖爽感，之后加入通关奖励。base 是预训练结束的检查点。joint 从头就同时奖励两者。win 只奖励通关。free 去掉分数差正则项。bare 从头关闭图谱。off 与 boost 是相同 full 权重推理时关闭图谱或放大四倍的对照。

--trace 可选，请使用新的文件名。complete_j 是整局战斗规则分，无法替代真人评价。详情见 GRAPH67.md。
"""


def main():
    report = json.loads(Path("results/graph67.json").read_text())
    files = {
        tag: Path(f"results/graph67-{tag}.json")
        for tag in (
            "validate",
            "swap",
            "cross",
            "picks",
            "case",
            "context",
            "panel",
            "graph",
            "wins",
            "followup",
            "delta",
            "stage",
        )
    }
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    for k in ("validate", "swap", "cross", "panel", "graph"):
        if digest(files[k]) != report["validation" if k == "validate" else k]:
            raise ValueError("unmatched " + k)
    for k in ("picks", "wins"):
        if docs[k]["files"] != report["files"]:
            raise ValueError("different runs")
    for k in ("full", "base", "joint", "free"):
        if (
            docs["delta"]["models"][k] != report["locks"][k]["source"]
            or docs["followup"]["arms"][k]["model"] != report["locks"][k]["source"]
        ):
            raise ValueError("mismatched combat actor")
    archive(g67_eval, 67, GUIDE, [*map(str, files.values()), "GRAPH67.md"], binary=BIN)


if __name__ == "__main__":
    main()
