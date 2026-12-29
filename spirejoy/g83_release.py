"""Package the offline scratch models and check against the paired run manifests."""

import gzip
import json
from pathlib import Path

import g83_eval
from g54_release import archive
from g74_mix import BIN
from g76_schedule import HOLD
from v8_collect import digest

GUIDE = """# Scratch 83 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。建议先试 strict。各组在完整开局评测中尚无通关记录。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 208100000 --model strict --trace example.json
uv run --no-project python play.py Ironclad 208100000 --model full
uv run --no-project python play.py Silent 208100000 --model win
~~~

策略从随机初始化开始。strict 先用规则爽感，再加入整局通关奖励。full 在第二阶段仅为前两幕的抓牌分叉另计当幕 Boss 通过奖励。bare 关闭图谱重训，win 只用整局通关。prior 为上轮严格组。本次四组在第二阶段共享部分还原的训练起点。base 是第 64 批。off 和 boost 仅在 full 推理时关掉或放大图谱。cold 和 sharpen 分别将 full 与 strict 的战斗温度改为 0.3。complete_j 是终局代理分，未经盲评。用新文件名保存 --trace。详见 GRAPH83.md。
"""


def main():
    report = json.loads(Path("results/graph83.json").read_text())
    tags = (
        "picks",
        "panel",
        "signal",
        "wins",
        "effect",
        "cases",
        "exam",
        "late",
        "double",
        "distance",
        "scale",
        "draft",
        "screen",
        "diverge",
        "fresh",
        "repeat",
        "audit",
        "usage",
        "choices",
        "alignment",
        "settlement",
        "strict-settlement",
        "strict-cases",
    )
    files = {k: Path(f"results/graph83-{k}.json") for k in tags}
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    if (
        report["panel"] != digest(files["panel"])
        or report["exam"] != digest(files["exam"])
        or docs["panel"]["source"]["actor"] != report["locks"]["full"]
        or docs["repeat"]["code"] != digest(Path("g83_repeat.py"))
        or any(
            report["training"][k]["history"] != d["history"]
            or report["training"][k]["phases"]["joint"]["observed_drafts"]
            != d["observed"]
            for k, d in docs["repeat"]["arms"].items()
        )
        or any(
            docs[k]["code"] != digest(Path(f"g83_{k}.py"))
            for k in ("late", "draft", "screen", "alignment")
        )
        or docs["panel"]["source"]["code"] != digest(Path("g83_panel.py"))
        or docs["scale"]["code"] != digest(Path("g83_scale.py"))
        or docs["scale"]["source"] != digest(files["late"])
        or docs["distance"]["code"] != digest(Path("g83_distance.py"))
        or any(
            report["training"][k]["history"] != d["history"]
            for k, d in docs["distance"]["arms"].items()
        )
        or docs["double"]["code"] != digest(Path("g83_double.py"))
        or docs["double"]["parent"] != report["locks"]["full"]
        or docs["double"]["reference"] != report["files"]["full"]
        or docs["double"]["log"] != digest(Path("runs/g83/double.jsonl"))
        or docs["late"]["panel"] != digest(files["draft"])
        or docs["late"]["manifest"] != digest(Path("runs/g83/late/manifest"))
        or docs["draft"]["log"] != digest(Path("runs/g83/draft.jsonl"))
        or any(
            docs[t]["panel"] != digest(HOLD)
            or docs[t]["actor"]["source"] != report["locks"]["prior"]["source"]
            for t in ("screen", "draft")
        )
        or any(v != report["locks"][k] for k, v in docs["late"]["actors"].items())
        or any(
            digest(Path("runs/g83") / (k + ".screen")) != d
            for k, d in docs["screen"]["logs"].items()
        )
        or docs["diverge"]["code"] != digest(Path("g83_diverge.py"))
        or any(report["files"][k] != v for k, v in docs["diverge"]["files"].items())
        or docs["fresh"]["code"] != digest(Path("g83_fresh.py"))
        or docs["fresh"]["weights"] != report["training"]["strict"]["weights"]
        or docs["fresh"]["matched_batches"] != 128
        or docs["fresh"]["plan"] != docs["exam"]["plan"]
        or gzip.decompress(Path("results/graph82-plan.json.gz").read_bytes())
        != Path("runs/g82/plan.json").read_bytes()
        or docs["exam"]["code"] != digest(Path("g83_exam.py"))
        or docs["exam"]["plan"] != digest(Path("runs/g82/plan.json"))
        or any(
            digest(Path("runs/g83") / (k + ".exam")) != v
            for k, v in docs["exam"]["logs"].items()
        )
        or report["bank"] != digest(Path("results/graph82-pool.json"))
        or report["audit"] != digest(files["audit"])
        or docs["audit"]["code"] != digest(Path("g83_gate.py"))
        or docs["strict-settlement"]["data"] != report["files"]["strict"]
        or docs["strict-settlement"]["actors"] != report["locks"]["strict"]
        or docs["strict-settlement"]["code"] != digest(Path("g83_settlement.py"))
        or docs["strict-cases"]["source"] != report["files"]["strict"]
        or docs["strict-cases"]["code"] != digest(Path("g83_cases.py"))
        or docs["cases"]["code"] != digest(Path("g83_cases.py"))
        or docs["settlement"]["data"] != report["files"]["full"]
        or docs["settlement"]["code"] != digest(Path("g83_settlement.py"))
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
        or any(report["locks"][k] != d for k, d in docs["exam"]["actors"].items())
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
    archive(
        g83_eval,
        83,
        GUIDE,
        [*extra, "GRAPH83.md", "g83_policy.py"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
