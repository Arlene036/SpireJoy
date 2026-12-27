"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g72_eval
from g54_release import archive
from g70_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 72 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 185100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 185100000 --model gate
uv run --no-project python play.py Silent 185100000 --model win
~~~

full 先用爽感预训练，再把通关加入奖励。base 只完成预训练，win 全程只奖励通关，bare 全程关闭图谱。full 用预训练分布约束抓牌，free 去掉抓牌分数极差限制，gate 只约束跳过与拿牌总量，rank 只约束牌之间的相对选择，spread 使用旧的极差限制，bridge 加过幕信号。off 关闭推理图谱，boost 使用四倍图谱，block 增加战斗试算，prior 为上一轮 terminal 组。所有版本都使用本项目从随机初始化训练的权重。

--trace 用于导出对局记录，请选新文件名。complete_j 是整局规则分。详情见 GRAPH72.md。
"""


def main():
    report = json.loads(Path("results/graph72.json").read_text())
    files = {
        k: Path(f"results/graph72-{k}.json")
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
            "follow",
            "gradient",
            "pressure",
            "unpicked",
            "repeat",
        )
    }
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        digest(files["training"]) != report["curriculum"]
        or docs["gradient"]["plan"] != report["curriculum"]
        or docs["gradient"]["actor"] != report["training"]["full"]["tensors"]["64"]
        or docs["gradient"]["source"] != digest(Path("g72_gradient.py"))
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
    if (
        docs["unpicked"]["actor_records"] != report["files"]["full"]
        or docs["unpicked"]["source"] != digest(Path("g72_unpicked.py"))
        or docs["pressure"]["code"] != digest(Path("g72_pressure.py"))
    ):
        raise ValueError("stale supplementary probes")
    if docs["repeat"]["files"] != {k: report["files"][k] for k in ("full", "block")}:
        raise ValueError("different repeat probe")
    for k in ("windows", "signal"):
        if digest(files[k]) != report[k]:
            raise ValueError("inconsistent diagnostics")
    if any(docs[k]["panel"] != digest(files["panel"]) for k in ("signal", "pressure")):
        raise ValueError("different panel")
    if any(
        docs["windows"][k]["history"] != x["history"]
        for k, x in report["training"].items()
    ):
        raise ValueError("different training logs")
    if docs["follow"]["parent"] != digest(Path("results/graph72-choices.json")):
        raise ValueError("changed opportunity tests")
    archive(
        g72_eval,
        72,
        GUIDE,
        [*map(str, files.values()), "GRAPH72.md"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
