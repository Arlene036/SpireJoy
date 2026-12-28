"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g78_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 78 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 197100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 197100000 --model joy
uv run --no-project python play.py Silent 197100000 --model win
~~~

策略从随机初始化开始。full 先用规则爽感，再加入整局通关奖励，joy 两阶段都只用规则爽感。两组第二阶段都练习了成功历史中的部分起点。win 只用通关。bare 从一开始就没有图谱。strict 沿用前一份训练日程，prior 是试算蒸馏对照。base 是第一阶段末。off 和 boost 仅在 full 推理时关掉或放大图谱。cold 和 sharpen 分别将 full 与 strict 的战斗温度改为 0.3。complete_j 是终局代理分，未经盲评。用新文件名保存 --trace。详见 GRAPH78.md。
"""


def main():
    report = json.loads(Path("results/graph78.json").read_text())
    tags = (
        "picks",
        "panel",
        "signal",
        "wins",
        "effect",
        "cases",
        "exam",
        "front",
        "distance",
        "repeat",
        "alignment",
        "settlement",
    )
    files = {k: Path(f"results/graph78-{k}.json") for k in tags}
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        report["panel"] != digest(files["panel"])
        or report["exam"] != digest(files["exam"])
        or docs["panel"]["source"]["actor"] != report["locks"]["full"]
        or docs["repeat"]["code"] != digest(Path("g78_repeat.py"))
        or docs["repeat"]["plan"] != docs["exam"]["plan"]
        or any(report["locks"][k] != v for k, v in docs["repeat"]["policies"].items())
        or docs["distance"]["code"] != digest(Path("g78_distance.py"))
        or docs["distance"]["bank"] != docs["front"]["bank"]
        or docs["distance"]["plan"] != docs["exam"]["plan"]
        or any(report["locks"][k] != v for k, v in docs["distance"]["actors"].items())
        or docs["settlement"]["data"] != report["files"]["full"]
        or docs["settlement"]["code"] != digest(Path("g78_settlement.py"))
        or docs["alignment"]["training_pairs"]["history"]
        != report["training"]["full"]["history"]
        or docs["alignment"]["panel"] != report["panel"]
        or any(
            docs["alignment"]["sources"][k + step] != d
            for k, t in report["training"].items()
            for step, d in t["tensors"].items()
        )
        or docs["signal"]["panel"] != report["panel"]
        or any(docs[k]["files"] != report["files"] for k in ("wins", "picks"))
        or docs["effect"]["actor_records"] != report["files"]["full"]
        or any(report["locks"][k] != d for k, d in docs["exam"]["policies"].items())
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
    archive(g78_eval, 78, GUIDE, [*map(str, files.values()), "GRAPH78.md"], binary=BIN)


if __name__ == "__main__":
    main()
