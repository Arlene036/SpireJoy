"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g75_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 75 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 191100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 191100000 --model free
uv run --no-project python play.py Silent 191100000 --model win
~~~

所有模型都来自自训。full 从随机初始化开始，先只奖励规则爽感，再加入整局通关。free 取消第一阶段抓牌分差约束，win 只按通关奖励，bare 始终无图，standard 从相同的预训练结果按原来的训练起点分布微调。base 只有第一阶段，prior 为上一轮共用头对照。off 仅推理时关图，boost 用四倍图谱强度，old 恢复旧战斗试算。终局规则分 complete_j 未经真人盲评。加 --trace 可保存对局，避免使用已有文件名。详见 GRAPH75.md。
"""


def main():
    report = json.loads(Path("results/graph75.json").read_text())
    tags = (
        "picks",
        "panel",
        "pilot",
        "pressure",
        "signal",
        "select",
        "gradient",
        "wins",
        "effect",
        "retest",
        "near",
        "cases",
    )
    files = {k: Path(f"results/graph75-{k}.json") for k in tags}
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        report["panel"] != digest(files["panel"])
        or docs["cases"]["source"] != report["files"]["full"]
        or docs["near"]["actors"]
        != {k: report["locks"][k] for k in ("base", "full", "standard")}
        or docs["near"]["curriculum"] != digest(Path("runs/g75/late-plan.json"))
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
        or docs["select"]["panel"] != report["panel"]
        or docs["select"]["retest"] != digest(files["retest"])
        or docs["select"]["code"] != digest(Path("g75_select.py"))
        or docs["gradient"]["source"] != digest(Path("g75_gradient.py"))
        or any(
            docs["gradient"]["checkpoints"][arm + str(i)]["origin"]
            != report["training"][arm]["tensors"][str(i)]
            for arm in ("free", "full")
            for i in (0, 16, 32, 48)
        )
        or docs["pilot"]["runner"] != digest(Path(BIN))
        or docs["pilot"]["code"] != digest(Path("g75_pilot.py"))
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
    archive(g75_eval, 75, GUIDE, [*map(str, files.values()), "GRAPH75.md"], binary=BIN)


if __name__ == "__main__":
    main()
