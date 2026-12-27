"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g69_eval
from g54_release import archive
from g69_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 69 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 179100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 179100000 --model free
uv run --no-project python play.py Silent 179100000 --model win
~~~

full 先用爽感预训练，再把通关加入奖励。base 只完成预训练，win 全程只奖励通关，bare 全程关闭图谱。free 撤去非选牌构筑决策的锚定约束。coupled 在 free 的基础上沿用直接相加的图谱打分和温度 1。off 与 warm 用 full 权重分别关闭推理图谱或将选牌条件温度恢复到 1。所有版本都使用本项目从随机初始化训练的权重。

--trace 用于导出对局记录，请选新文件名。complete_j 是整局规则分。详情见 GRAPH69.md。
"""


def main():
    report = json.loads(Path("results/graph69.json").read_text())
    files = {
        k: Path(f"results/graph69-{k}.json")
        for k in (
            "picks",
            "case",
            "context",
            "panel",
            "wins",
            "training",
            "effect",
            "distance",
            "draft",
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
    for k, lock in docs["distance"]["actors"].items():
        if lock != report["locks"][k]:
            raise ValueError("changed prefix model")
    if docs["draft"]["actor"] != report["locks"]["full"]:
        raise ValueError("changed prefix draft actor")
    if docs["follow"]["parent"] != digest(Path("results/graph69-choices.json")):
        raise ValueError("changed opportunity tests")
    archive(
        g69_eval,
        69,
        GUIDE,
        [*map(str, files.values()), "GRAPH69.md"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
