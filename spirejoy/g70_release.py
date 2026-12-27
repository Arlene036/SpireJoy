"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g70_eval
from g54_release import archive
from g70_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 70 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 181100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 181100000 --model single
uv run --no-project python play.py Silent 181100000 --model win
~~~

full 先用爽感预训练，再把通关加入奖励。base 只完成预训练，win 全程只奖励通关，bare 全程关闭图谱。single 只用第一条分支结果更新，full 在指定的后期选牌上使用五次结果的均值。off 在推理时关闭图谱，block 改变战斗试算，prior 使用上一版。所有版本都使用本项目从随机初始化训练的权重。

--trace 用于导出对局记录，请选新文件名。complete_j 是整局规则分。详情见 GRAPH70.md。
"""


def main():
    report = json.loads(Path("results/graph70.json").read_text())
    files = {
        k: Path(f"results/graph70-{k}.json")
        for k in (
            "picks",
            "case",
            "context",
            "panel",
            "wins",
            "training",
            "effect",
            "repeats",
            "pilot",
            "signal",
            "origin",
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
    for k in ("repeats", "pilot"):
        if digest(files[k]) != report[k]:
            raise ValueError("changed evidence")
    if docs["signal"]["panel"] != digest(files["panel"]) or docs["origin"][
        "controls"
    ] != digest(Path("results/graph70.json")):
        raise ValueError("changed diagnostic data")
    if any(
        docs["repeats"][k]["history"] != x["history"]
        for k, x in report["training"].items()
    ):
        raise ValueError("different training histories")
    if docs["follow"]["parent"] != digest(Path("results/graph70-choices.json")):
        raise ValueError("changed opportunity tests")
    archive(
        g70_eval,
        70,
        GUIDE,
        [*map(str, files.values()), "GRAPH70.md"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
