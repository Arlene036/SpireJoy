"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g71_eval
from g54_release import archive
from g70_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 71 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 183100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 183100000 --model terminal
uv run --no-project python play.py Silent 183100000 --model win
~~~

full 先用爽感预训练，再把通关加入奖励。base 只完成预训练，win 全程只奖励通关，bare 全程关闭图谱。terminal 保留整局终局奖励，full 在抓牌分叉上同时考虑后三战运转，bridge 额外测试过幕反馈。off 在推理时关闭图谱，block 改变战斗试算，prior 使用上一版。所有版本都使用本项目从随机初始化训练的权重。

--trace 用于导出对局记录，请选新文件名。complete_j 是整局规则分。详情见 GRAPH71.md。
"""


def main():
    report = json.loads(Path("results/graph71.json").read_text())
    files = {
        k: Path(f"results/graph71-{k}.json")
        for k in (
            "picks",
            "case",
            "context",
            "panel",
            "wins",
            "training",
            "effect",
            "windows",
            "signal",
            "swap",
            "follow",
        )
    }
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        digest(files["training"]) != report["curriculum"]
        or digest(files["panel"]) != report["panel"]
    ):
        raise ValueError("different data")
    if docs["panel"]["source"]["actor"] != report["locks"]["full"]:
        raise ValueError("different panel")
    for k in ("picks", "wins"):
        if docs[k]["files"] != report["files"]:
            raise ValueError("different runs")
    for k, d in docs["context"]["files"].items():
        if d != report["files"][k] or docs["case"][k]["source"] != d:
            raise ValueError("different case source")
    if docs["effect"]["actor_records"] != report["files"]["full"]:
        raise ValueError("different draft records")
    for k in ("windows", "signal"):
        if digest(files[k]) != report[k]:
            raise ValueError("inconsistent diagnostics")
    if docs["signal"]["panel"] != digest(files["panel"]):
        raise ValueError("different panel")
    if any(
        docs["windows"][k]["history"] != x["history"]
        for k, x in report["training"].items()
    ):
        raise ValueError("different training logs")
    if docs["follow"]["parent"] != digest(Path("results/graph71-choices.json")):
        raise ValueError("changed opportunity tests")
    for key in ("full", "base"):
        if (
            docs["swap"]["files"][key] != report["files"][key]
            or docs["swap"]["actors"][key] != report["locks"][key]
        ):
            raise ValueError("changed swap parents")
    archive(
        g71_eval,
        71,
        GUIDE,
        [*map(str, files.values()), "GRAPH71.md"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
