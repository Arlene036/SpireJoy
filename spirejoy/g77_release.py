"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g77_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 77 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 195100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 195100000 --model free
uv run --no-project python play.py Silent 195100000 --model win
~~~

策略从随机初始化开始。第一阶段只用规则爽感，第二阶段加通关。full 和 light 还在战斗中学习自己的短期试算，权重为 1 和 0.1。strict 无蒸馏。naked 和 control 从 full、strict 关闭试算，cold 和 sharpen 把对应的战斗温度改至 0.3。base 是第一阶段末。win 为纯通关，prior 是旧主组。free 和 bare 是旧的预训练无分差限制和全程无图谱组。off 和 boost 仅在 full 推理时关掉或放大图谱。complete_j 是终局代理分，未经盲评。用新文件名保存 --trace。详见 GRAPH77.md。
"""


def main():
    report = json.loads(Path("results/graph77.json").read_text())
    tags = (
        "picks",
        "panel",
        "signal",
        "wins",
        "effect",
        "cases",
        "exam",
        "fork",
        "challenge",
        "alignment",
        "search",
        "settlement",
    )
    files = {k: Path(f"results/graph77-{k}.json") for k in tags}
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        report["panel"] != digest(files["panel"])
        or report["exam"] != digest(files["exam"])
        or docs["panel"]["source"]["actor"] != report["locks"]["full"]
        or docs["challenge"]["code"] != digest(Path("g77_challenge.py"))
        or any(
            d["policy"] != report["locks"][a]
            for a, d in docs["challenge"]["arms"].items()
        )
        or docs["fork"]["source"]["code"] != digest(Path("g77_fork.py"))
        or docs["fork"]["source"]["plan"] != docs["exam"]["plan"]
        or docs["settlement"]["data"] != report["files"]["full"]
        or docs["settlement"]["code"] != digest(Path("g77_settlement.py"))
        or docs["search"]["log"] != docs["exam"]["logs"]["full"]
        or docs["search"]["code"] != digest(Path("g77_search.py"))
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
    archive(g77_eval, 77, GUIDE, [*map(str, files.values()), "GRAPH77.md"], binary=BIN)


if __name__ == "__main__":
    main()
