"""Verify evidence against its source cohorts before packaging all scratch policies."""

import json
from pathlib import Path

import g85_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 85 · 离线研究包

适用于 Apple Silicon macOS。解压后在终端进入该目录运行，不连接游戏。
请明确指定模型。默认 full 为全选项对照。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 212100000 --model rank --trace example.json
uv run --no-project python play.py Ironclad 212100000 --model flat
uv run --no-project python play.py Silent 212100000 --model off
~~~

rank 只在候选卡之间增加排序学习，flat 用均匀分布替代该目标。late 改变后期
接管位置。strict 关闭这项学习，win 只用胜负，base 是 rank 的第一阶段。
off 与 control 分别关闭 rank 与 strict 的推理图谱。boost 把 rank 的图谱乘以 4。
cold 和 sharpen 分别调低 rank、strict 的战斗温度。complete_j 是规则分。
请给 --trace 指定新文件。本包用于实验复现，尚未达到通关目标。
"""


def main():
    paths = {
        p.stem.removeprefix("graph85-"): p
        for p in Path("results").glob("graph85-*.json")
    }
    docs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    main = json.loads(Path("results/graph85.json").read_text())
    if main["source"] != digest(Path("g85_report.py")):
        raise ValueError("report changed")
    for item in ("barrier", "bank", "panel", "audit"):
        if main[item] != digest(paths[item]):
            raise ValueError("different experiment")
    for item in ("picks", "wins"):
        if docs[item]["files"] != main["files"]:
            raise ValueError("different matched cohort")
    for actor in ("full", "rank", "late"):
        proof = docs[actor + "-proof"]
        if (
            proof["data"] != main["files"][actor]
            or proof["actor"] != main["locks"][actor]
            or proof["source"] != digest(Path("g85_proof.py"))
        ):
            raise ValueError("different replay")
    for actor in ("rank", "late"):
        cases = docs[actor + "-cases"]
        if (
            cases["code"] != digest(Path("g85_cases.py"))
            or cases["source"] != main["files"][actor]
            or cases["graph"] != digest(Path("knowledge/graph.json"))
        ):
            raise ValueError("changed case study")
    barrier = docs["barrier"]["lock"]
    if (
        barrier["source"] != digest(Path("g85_boss.py"))
        or barrier["cohort"] != main["files"]["strict"]
        or barrier["actor"] != main["locks"]["strict"]
        or docs["effect"]["actor_records"] != main["files"]["rank"]
        or docs["audit"]["panel"] != main["panel"]
        or docs["conflict"]["panel"] != main["panel"]
        or docs["conflict"]["data"] != main["files"]["rank"]
        or docs["conflict"]["full_data"] != main["files"]["full"]
        or docs["conflict"]["lexicon"]
        != digest(Path("runs/g39/fast/build/examples/solo.json"))
        or any(
            lock != main["locks"][k] for k, lock in docs["conflict"]["actors"].items()
        )
        or docs["panel"]["source"]["code"] != digest(Path("g85_panel.py"))
        or docs["bank"]["frozen"] != digest(Path("results/graph85-plan.json.gz"))
    ):
        raise ValueError("different evidence")
    for item in ("audit", "picks", "wins", "bank", "conflict"):
        if docs[item]["source"] != digest(Path(f"g85_{item}.py")):
            raise ValueError("analysis changed")
    extra = [
        str(p)
        for k, p in sorted(paths.items())
        if k not in {"audit", "usage", "choices"}
    ]
    archive(
        g85_eval,
        85,
        GUIDE,
        [*extra, "GRAPH85.md", "g85_policy.py", "g85_train.py"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
