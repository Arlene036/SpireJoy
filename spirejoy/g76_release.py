"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g76_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 76 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 193100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 193100000 --model free
uv run --no-project python play.py Silent 193100000 --model win
~~~

参数从随机初始化开始，full 先按规则爽感训练，再加通关和限定于首领战的胜负辅助项。strict 关闭辅助项，win 只看整局通关，combat 在 win 上加辅助项，free 预训练不限制抓牌分差，bare 训练和评测始终无图谱。base 为 full 的第一阶段，prior 为上轮主组。off 仅推理时关图，boost 用四倍图谱强度，old 用较少战斗试算。complete_j 是终局规则分，未经真人盲评。加 --trace 可保存对局，请使用新文件名。详见 GRAPH76.md。
"""


def main():
    report = json.loads(Path("results/graph76.json").read_text())
    tags = (
        "picks",
        "panel",
        "signal",
        "wins",
        "effect",
        "cases",
        "exam",
        "swap",
        "alignment",
        "search",
        "settlement",
    )
    files = {k: Path(f"results/graph76-{k}.json") for k in tags}
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        report["panel"] != digest(files["panel"])
        or report["exam"] != digest(files["exam"])
        or docs["panel"]["source"]["actor"] != report["locks"]["full"]
        or any(
            docs["swap"]["inputs"][k] != report["files"][k]
            for k in ("full", "base", "strict")
        )
        or docs["swap"]["code"] != digest(Path("g76_swap.py"))
        or docs["settlement"]["data"] != report["files"]["full"]
        or docs["settlement"]["code"] != digest(Path("g76_settlement.py"))
        or docs["search"]["log"] != docs["exam"]["logs"]["full"]
        or docs["search"]["code"] != digest(Path("g76_search.py"))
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
    archive(g76_eval, 76, GUIDE, [*map(str, files.values()), "GRAPH76.md"], binary=BIN)


if __name__ == "__main__":
    main()
