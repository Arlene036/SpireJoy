"""Package the offline scratch models and check against the paired run manifests."""

import gzip
import json
from pathlib import Path

import g81_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 81 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 203100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 203100000 --model strict
uv run --no-project python play.py Silent 203100000 --model win
~~~

策略从随机初始化开始。strict 先用规则爽感，再加入整局通关奖励。full 在第二阶段另加前两幕 Boss 通关计分。bare 关闭图谱重训，win 只用整局通关。prior 为从首层微调的 strict 对照。本次四组在第二阶段共享部分还原的训练起点。base 是第 64 批。off 和 boost 仅在 full 推理时关掉或放大图谱。cold 和 sharpen 分别将 full 与 strict 的战斗温度改为 0.3。complete_j 是终局代理分，未经盲评。用新文件名保存 --trace。详见 GRAPH81.md。
"""


def main():
    report = json.loads(Path("results/graph81.json").read_text())
    tags = (
        "picks",
        "panel",
        "signal",
        "wins",
        "effect",
        "cases",
        "exam",
        "fresh",
        "pool",
        "swap",
        "handoff",
        "repeat",
        "activation",
        "audit",
        "usage",
        "choices",
        "alignment",
        "settlement",
        "strict-settlement",
        "strict-cases",
    )
    files = {k: Path(f"results/graph81-{k}.json") for k in tags}
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        report["panel"] != digest(files["panel"])
        or report["exam"] != digest(files["exam"])
        or docs["panel"]["source"]["actor"] != report["locks"]["full"]
        or docs["activation"]["code"] != digest(Path("g81_activation.py"))
        or docs["activation"]["panel"] != digest(files["settlement"])
        or docs["repeat"]["code"] != digest(Path("g81_repeat.py"))
        or any(
            report["training"][k]["history"] != d["history"]
            or report["training"][k]["phases"]["joint"]["observed_drafts"]
            != d["observed"]
            for k, d in docs["repeat"]["arms"].items()
        )
        or docs["fresh"]["code"] != digest(Path("g81_fresh.py"))
        or docs["fresh"]["weights"] != report["training"]["strict"]["weights"]
        or docs["fresh"]["matched_batches"] != 128
        or docs["fresh"]["actor"] != "strict"
        or docs["fresh"]["plan"] != docs["handoff"]["plan"]
        or gzip.decompress(Path("results/graph81-plan.json.gz").read_bytes())
        != Path("runs/g81/plan.json").read_bytes()
        or docs["swap"]["code"] != digest(Path("g81_swap.py"))
        or docs["swap"]["records"] != digest(Path("runs/g81/swap.jsonl"))
        or any(
            docs["swap"]["policies"][k] != report["locks"][k]
            or docs["swap"]["controls"][k] != report["files"][k]
            for k in ("base", "strict")
        )
        or docs["handoff"]["code"] != digest(Path("g81_handoff.py"))
        or docs["handoff"]["source"] != digest(Path("runs/g78/terminal.jsonl"))
        or docs["handoff"]["plan"] != digest(Path("runs/g81/plan.json"))
        or any(report["locks"][k] != v for k, v in docs["handoff"]["models"].items())
        or report["bank"] != digest(files["pool"])
        or any(digest(Path(f)) != d for f, d in docs["pool"]["files"].items())
        or report["audit"] != digest(files["audit"])
        or docs["strict-settlement"]["data"] != report["files"]["strict"]
        or docs["strict-settlement"]["actors"] != report["locks"]["strict"]
        or docs["strict-settlement"]["code"] != digest(Path("g81_settlement.py"))
        or docs["strict-cases"]["source"] != report["files"]["strict"]
        or docs["strict-cases"]["code"] != digest(Path("g81_cases.py"))
        or docs["cases"]["code"] != digest(Path("g81_cases.py"))
        or docs["settlement"]["data"] != report["files"]["full"]
        or docs["settlement"]["code"] != digest(Path("g81_settlement.py"))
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
    # The common packager already writes these three reports.
    extra = [
        str(path)
        for key, path in files.items()
        if key not in ("audit", "usage", "choices")
    ]
    archive(g81_eval, 81, GUIDE, [*extra, "GRAPH81.md"], binary=BIN)


if __name__ == "__main__":
    main()
