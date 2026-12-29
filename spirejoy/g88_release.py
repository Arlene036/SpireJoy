"""Bundle only verified G88 models and aggregate evidence for local replay."""

import json
from pathlib import Path

import g88_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 88 · 本地研究包

适用于 Apple Silicon macOS。解压后在目录内运行，不连接游戏。默认 full。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 218100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 218100000 --model binary
uv run --no-project python play.py Silent 218100000 --model off
~~~

binary 只学整局胜负。base 是爽感预训练。middle 与 repeat 比较战斗中段分叉的一次和四次续局。
broad 和 dense 分别加 768 和 3,072 个独立战斗位置。full 在 dense 基础上额外练习战斗。
off 关闭图谱，boost 使用四倍权重。net 关闭战斗搜索，search 只用搜索出牌。后三种与 off 的构筑网络都使用 full。
complete_j 是规则分数。所有模型都用于离线研究，非游戏助手更新。--trace 写出回放，请用新的文件名。
"""


def main():
    paths = {
        p.stem.removeprefix("graph88-"): p
        for p in Path("results").glob("graph88-*.json")
    }
    docs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    report = json.loads(Path("results/graph88.json").read_text())
    if report["source"] != digest(Path("g88_report.py")):
        raise ValueError("summary changed")
    for tag in ("panel", "fights", "signal", "bank", "audit"):
        if report[tag] != digest(paths[tag]):
            raise ValueError("different experiment")
    for tag in ("picks", "wins"):
        if docs[tag]["files"] != report["files"]:
            raise ValueError("different cohort")
    for key in ("full", "binary", "dense"):
        refund = docs[key + "-refund"]
        if (
            refund["source"] != digest(Path("g88_chain.py"))
            or refund["records"] != report["files"][key]
        ):
            raise ValueError("wrong refund cohort")
        proof = docs[key + "-proof"]
        cases = docs[key + "-cases"]
        if (
            proof["data"] != report["files"][key]
            or proof["trace_code"] != digest(Path("g87_trace.py"))
            or proof["actor"] != report["locks"][key]
            or proof["source"] != digest(Path("g88_proof.py"))
            or cases["code"] != digest(Path("g88_cases.py"))
            or cases["source"] != report["files"][key]
            or cases["graph"] != digest(Path("knowledge/graph.json"))
        ):
            raise ValueError("different replays")
    for tag in ("audit", "signal", "picks", "wins", "conflict"):
        if docs[tag]["source"] != digest(Path("g88_" + tag + ".py")):
            raise ValueError("analysis changed")
    for tag in ("audit", "signal"):
        if any(docs[tag][name] != report[name] for name in ("fights", "panel")):
            raise ValueError("diagnostic dataset changed")
    conflict = docs["conflict"]
    if (
        docs["panel"]["source"]["code"] != digest(Path("g88_panel.py"))
        or docs["fights"]["code"] != digest(Path("g88_fights.py"))
        or conflict["panel"] != report["panel"]
        or conflict["full_data"] != report["files"]["full"]
        or conflict["data"] != report["files"]["middle"]
        or any(report["locks"][k] != v for k, v in conflict["actors"].items())
        or docs["effect"]["actor_records"] != report["files"]["full"]
    ):
        raise ValueError("unverified source")
    late = docs["late"]
    if (
        late["inputs"]["code"] != digest(Path("g88_late.py"))
        or late["analysis"] != digest(Path("g88_restraint.py"))
        or late["inputs"]["actor"] != report["locks"]["middle"]
        or late["models"] != docs["restraint"]["models"]
    ):
        raise ValueError("wrong Act 2 inputs")
    skip = docs["restraint"]
    if (
        skip["panel"] != report["panel"]
        or skip["source"] != digest(Path("g88_restraint.py"))
        or any(report["locks"][k] != v for k, v in skip["models"].items())
    ):
        raise ValueError("unverified skip diagnostics")
    stages = docs["stages"]
    if (
        stages["code"] != digest(Path("g88_stages.py"))
        or any(stages["files"][k] != report["files"][k] for k in ("base", "full"))
        or stages["checkpoints"]["post"]["model"]["scratch.pt"]
        != report["training"]["full"]["post_tensor"]
        or stages["checkpoints"]["init"]["model"]["scratch.pt"]
        != report["training"]["full"]["tensors"]["0"]
    ):
        raise ValueError("checkpoint comparison mismatch")
    evolution = docs["evolution"]
    if (
        evolution["panel"] != report["fights"]
        or evolution["post"] != report["training"]["full"]["post_tensor"]
        or evolution["source"] != digest(Path("g88_evolution.py"))
        or any(
            report["training"][k]["tensors"] != v
            for k, v in evolution["actors"].items()
        )
    ):
        raise ValueError("changed raw combat attribution")
    extra = [
        str(p)
        for k, p in sorted(paths.items())
        if k not in {"audit", "usage", "choices"}
    ]
    archive(
        g88_eval,
        88,
        GUIDE,
        [
            *extra,
            "GRAPH87.md",
            "g88_policy.py",
            "g88_train.py",
            "g88_bank.py",
            "g88_play.py",
            "g88_ablate.py",
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
