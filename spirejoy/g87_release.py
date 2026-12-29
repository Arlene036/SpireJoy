"""Bundle only verified G87 models and aggregate evidence for local replay."""

import json
from pathlib import Path

import g87_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 87 · 本地研究包

适用于 Apple Silicon macOS。解压后在目录内运行，不连接游戏。默认 full。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 216100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 216100000 --model binary
uv run --no-project python play.py Silent 216100000 --model off
~~~

binary 全程只用胜负。base 为只学爽感的第一阶段。middle 和 full 都在
战斗中段分叉。middle 只用首条续局生成辅助标签，full 合并四条。fight 是
此前的自训参照。off 和 boost 单独关闭或放大图谱，cold 仅把战斗温度调低。
complete_j 为规则值。请给 --trace 指定新文件。实验模型未部署。
"""


def main():
    paths = {
        p.stem.removeprefix("graph87-"): p
        for p in Path("results").glob("graph87-*.json")
    }
    docs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    report = json.loads(Path("results/graph87.json").read_text())
    if report["source"] != digest(Path("g87_report.py")):
        raise ValueError("summary changed")
    for tag in ("panel", "fights", "signal", "bank", "audit"):
        if report[tag] != digest(paths[tag]):
            raise ValueError("different experiment")
    for tag in ("picks", "wins"):
        if docs[tag]["files"] != report["files"]:
            raise ValueError("different cohort")
    for key in ("full", "binary", "middle"):
        proof = docs[key + "-proof"]
        cases = docs[key + "-cases"]
        if (
            proof["data"] != report["files"][key]
            or proof["trace_code"] != digest(Path("g87_trace.py"))
            or proof["actor"] != report["locks"][key]
            or proof["source"] != digest(Path("g87_proof.py"))
            or cases["code"] != digest(Path("g87_cases.py"))
            or cases["source"] != report["files"][key]
            or cases["graph"] != digest(Path("knowledge/graph.json"))
        ):
            raise ValueError("different replays")
    for tag in ("audit", "signal", "picks", "wins", "conflict"):
        if docs[tag]["source"] != digest(Path("g87_" + tag + ".py")):
            raise ValueError("analysis changed")
    for tag in ("audit", "signal"):
        if any(docs[tag][name] != report[name] for name in ("fights", "panel")):
            raise ValueError("diagnostic dataset changed")
    conflict = docs["conflict"]
    if (
        docs["panel"]["source"]["code"] != digest(Path("g87_panel.py"))
        or docs["fights"]["code"] != digest(Path("g87_fights.py"))
        or conflict["panel"] != report["panel"]
        or conflict["full_data"] != report["files"]["full"]
        or conflict["data"] != report["files"]["fight"]
        or any(report["locks"][k] != v for k, v in conflict["actors"].items())
        or docs["effect"]["actor_records"] != report["files"]["full"]
    ):
        raise ValueError("unverified source")
    evolution = docs["evolution"]
    if (
        evolution["panel"] != report["fights"]
        or evolution["source"] != digest(Path("g87_evolution.py"))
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
        g87_eval,
        87,
        GUIDE,
        [*extra, "GRAPH87.md", "g87_policy.py", "g87_train.py"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
