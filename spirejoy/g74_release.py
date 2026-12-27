"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g74_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 74 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 189100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 189100000 --model rank
uv run --no-project python play.py Silent 189100000 --model win
~~~

所有模型都来自自训。full 从随机初始化开始，先只奖励规则爽感，再加入整局通关。它把拿不拿牌和拿哪张牌分成两个读出头。rank 共用一个头，win 只按通关奖励，bare 始终无图，late 从相同的预训练结果在更晚的局面微调。base 只有第一阶段，prior 为上一轮对照。off 仅推理时关图，boost 用四倍图谱强度，block 改战斗试算。终局规则分 complete_j 未经真人盲评。加 --trace 可保存对局，避免使用已有文件名。详见 GRAPH74.md。
"""


def main():
    report = json.loads(Path("results/graph74.json").read_text())
    tags = (
        "picks",
        "panel",
        "cross",
        "pressure",
        "signal",
        "wins",
        "effect",
        "retest",
        "near",
        "cases",
    )
    files = {k: Path(f"results/graph74-{k}.json") for k in tags}
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        report["panel"] != digest(files["panel"])
        or docs["cases"]["source"] != report["files"]["full"]
        or docs["near"]["actors"]
        != {k: report["locks"][k] for k in ("base", "full", "late")}
        or docs["near"]["curriculum"] != digest(Path("runs/g74/late-plan.json"))
        or docs["panel"]["source"]["actor"] != report["locks"]["full"]
        or any(
            docs[k]["panel"] != report["panel"]
            for k in ("pressure", "signal", "retest")
        )
        or any(docs[k]["files"] != report["files"] for k in ("wins", "picks"))
        or docs["effect"]["actor_records"] != report["files"]["full"]
        or any(
            v["history"] != report["training"][k]["history"]
            for k, v in docs["pressure"]["training"].items()
        )
        or docs["cross"]["actors"] != {k: report["locks"][k] for k in ("rank", "full")}
        or docs["cross"]["files"] != {k: report["files"][k] for k in ("rank", "full")}
        or docs["cross"]["cross"] != digest(Path("runs/g74/cross.jsonl"))
    ):
        raise ValueError("stale intervention or evaluation records")
    for name, subgroups in docs["cases"]["contexts"].items():
        (total,) = [
            b["counts"][name]
            for b in docs["effect"]["heroes"].values()
            if name in b["counts"]
        ]
        for metric, key in (
            ("n", "offered"),
            ("picks", "taken"),
            ("on", "on"),
            ("off", "off"),
        ):
            if abs(sum(x[metric] for x in subgroups.values()) - total[key]) > 1e-6:
                raise ValueError("wrong hero or offer count")
    archive(g74_eval, 74, GUIDE, [*map(str, files.values()), "GRAPH74.md"], binary=BIN)


if __name__ == "__main__":
    main()
