"""Verify the experiment locks and replay all released snapshots after extraction."""

import json
from pathlib import Path

import g65_eval
import g65_extra as extra
from g54_release import archive
from g64_mix import BIN
from g65_guide import BIN as guide
from g65_policy import BASE, TEST
from v8_collect import digest

GUIDE = """# Scratch 65 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在目录内运行。没有修改游戏或助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 171100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 171100000 --model win
uv run --no-project python play.py Silent 171100000 --model explore
~~~

full 是两阶段主组，抓牌只从同一菜单的分叉学习。mixed 保留整局对抓牌的影响。win 只奖励通关。base 是第一阶段结束时的主组。bare 从训练起关闭图谱。off 与 boost 沿用 full 权重，分别在推理时关闭图谱或将它放大四倍。

另有三组较短的后续实验。explore 和 resume 均从 base 开始，前者为所有合法抓牌选项保留探索概率，后者不加此项。binary 是同预算的纯胜负参照。三组都重置 Adam 再训练 48 批。不要直接与训练 96 批的主实验相减来估计正则效果。

--trace 为可选的本地导出，需使用新文件名。complete_j 是整局战斗规则分，不能替代真人评价。详情见 GRAPH65.md。
"""


def main():
    main = json.loads(Path("results/graph65.json").read_text())
    files = {
        s: Path("results/graph65-" + s + ".json")
        for s in (
            "validate",
            "balance",
            "extra",
            "reset",
            "pilot",
            "credit",
            "transfer",
            "execution",
            "search",
            "followup",
            "context",
            "case",
            "picks",
            "wins",
            "panel",
            "matched",
        )
    }
    data = {s: json.loads(p.read_text()) for s, p in files.items()}
    w = data["transfer"]["weights"]
    report = main["training"]
    prior = json.loads(Path("results/graph65-audit.json").read_text())
    if (
        main["source"] != digest(Path("g65_report.py"))
        or main["files"] != data["wins"]["files"]
        or main["validation"] != digest(files["validate"])
        or main["panel"] != digest(files["panel"])
        or data["reset"]["schedule"] != report["full"]["schedule"]
        or data["pilot"]["actor"] != report["full"]["weights"]["64"]
        or data["pilot"]["binary"] != digest(guide)
        or data["balance"]["actor"] != w["base"]
        or data["credit"]["64"]["verified"] != w["base"]
        or data["credit"]["16"]["verified"] != w["early"]
        or data["credit"]["panel"] != data["transfer"]["panel"]
        or data["credit"]["panel"] != prior["panel"]
        or data["credit"]["exports"]
        != [
            json.loads(line)["source"]["build"]
            for line in (BASE / "full/train.jsonl").read_text().splitlines()[:64]
        ]
        or any(
            digest(Path(f"g65_{tag}.py")) != data[tag]["code"]
            for tag in ("reset", "followup", "credit", "matched", "balance")
        )
        or any(
            digest(Path(f"g65_{tag}.py")) != data[tag]["source"]
            for tag in ("pilot", "execution", "search", "picks", "transfer", "wins")
        )
        or data["matched"]["panel"] != main["panel"]
        or data["panel"]["stamp"]["code"] != digest(Path("g65_panel.py"))
        or any(w[k] != v for k, v in data["matched"]["models"].items())
        or data["search"]["execution"] != digest(files["execution"])
        or data["picks"]["panel"] != digest(Path("results/graph15.json"))
        or data["context"]["source"] != digest(Path("knowledge/graph.json"))
        or data["followup"]["reference"]
        != digest(Path("results/graph62-followup.json"))
        or any(w[k] != v["model"] for k, v in data["followup"]["arms"].items())
        or any(w["full"] != v["model"] for v in data["followup"]["held_full"].values())
        or any(main["files"][k] != a["source"] for k, a in data["case"].items())
        or any(
            main["files"][k] != v
            for tag in ("context", "picks", "execution")
            for k, v in data[tag]["files"].items()
        )
        or any(data["validate"][k]["model"] != w[k] for k in (*report, "base"))
    ):
        raise ValueError("inconsistent experiment")
    snapshots = {}
    for key in extra.KEYS:
        c, e = extra.configure(key, "Silent", TEST[0])
        samples = extra.read(key)
        proof = data["extra"]["meta"][key]
        if (
            data["extra"]["files"][key] != digest(extra.file(key))
            or proof != extra.meta(key)
            or w[key] != proof["tensors"]
        ):
            raise ValueError("invalid secondary actor")
        snapshots[key] = (c, e, samples)
    archive(
        g65_eval,
        65,
        GUIDE,
        [*map(str, files.values()), "GRAPH65.md", "GRAPH65_EXTRA.md"],
        binary=BIN,
        checkpoints=snapshots,
    )


if __name__ == "__main__":
    main()
