"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g73_eval
from g54_release import archive
from g70_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 73 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 187100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 187100000 --model mean
uv run --no-project python play.py Silent 187100000 --model win
~~~

full 从随机初始化学到的爽感策略继续训练，比较同一选牌两条路径都占优的行动。mean 仅取分叉回报均值，all 额外使用所有配对差，future 对分叉加入近期战斗胜负，win 只奖整局通关，bare 从头不用图谱。base 只做了预训练，prior 为单流对照。off 仅推理关图，boost 推理时图谱四倍，block 改战斗试算。全部使用本项目自训模型。

--trace 用于导出对局记录，请选新文件名。complete_j 是整局规则分。详情见 GRAPH73.md。
"""


def main():
    report = json.loads(Path("results/graph73.json").read_text())
    files = {
        k: Path(f"results/graph73-{k}.json")
        for k in (
            "picks",
            "case",
            "context",
            "panel",
            "wins",
            "effect",
            "windows",
            "signal",
            "follow",
            "probe",
            "unpicked",
            "repeat",
            "rare",
            "cross",
        )
    }
    files["training"] = Path("results/graph72-training.json")
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        digest(files["training"]) != report["curriculum"]
        or digest(files["panel"]) != report["panel"]
        or docs["probe"]["panel"] != report["panel"]
        or docs["probe"]["code"] != digest(Path("g73_probe.py"))
        or docs["probe"]["models"]
        != {k: v["source"] for k, v in report["locks"].items()}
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
    if docs["unpicked"]["actor_records"] != report["files"]["full"] or docs["unpicked"][
        "source"
    ] != digest(Path("g73_unpicked.py")):
        raise ValueError("stale supplementary probes")
    if docs["repeat"]["files"] != {k: report["files"][k] for k in ("full", "block")}:
        raise ValueError("different repeat probe")
    for k in ("windows", "signal"):
        if digest(files[k]) != report[k]:
            raise ValueError("inconsistent diagnostics")
    if any(docs[k]["panel"] != digest(files["panel"]) for k in ("signal",)):
        raise ValueError("different panel")
    if any(
        docs["windows"][k]["history"] != x["history"]
        for k, x in report["training"].items()
    ):
        raise ValueError("different training logs")
    if docs["follow"]["parent"] != digest(Path("results/graph73-choices.json")):
        raise ValueError("changed opportunity tests")
    if (
        docs["rare"]["probe"] != digest(files["probe"])
        or docs["rare"]["code"] != digest(Path("g73_rare.py"))
        or docs["cross"]["actors"] != {k: report["locks"][k] for k in ("mean", "full")}
        or docs["cross"]["files"] != {k: report["files"][k] for k in ("mean", "full")}
        or docs["cross"]["code"] != digest(Path("g73_cross.py"))
        or docs["cross"]["cross"] != digest(Path("runs/g73/cross.jsonl"))
    ):
        raise ValueError("stale swap or rare-action diagnostics")
    archive(
        g73_eval,
        73,
        GUIDE,
        [*map(str, files.values()), "GRAPH73.md"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
