"""Bundle only verified G86 models and aggregate evidence for local replay."""

import json
from pathlib import Path

import g86_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 86 · 本地研究包

适用于 Apple Silicon macOS。解压后在目录内运行，不连接游戏。默认 full。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 214100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 214100000 --model binary
uv run --no-project python play.py Silent 214100000 --model off
~~~

binary 全程只用胜负。base 为只学爽感的第一阶段。wide 调整战斗训练起点，
fight 额外学习当前战斗胜负，full 也学习拿牌后下一战胜负。rank、win 为上一
批自训模型。off 和 boost 分别把 full 的推理图谱关掉和调为四倍，cold 仅调低
战斗温度。complete_j 为规则值。请给 --trace 指定新文件。实验模型未部署。
"""


def main():
    paths = {
        p.stem.removeprefix("graph86-"): p
        for p in Path("results").glob("graph86-*.json")
    }
    docs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    report = json.loads(Path("results/graph86.json").read_text())
    if report["source"] != digest(Path("g86_report.py")):
        raise ValueError("summary changed")
    for tag in ("panel", "fights", "elite", "signal", "bank", "audit"):
        if report[tag] != digest(paths[tag]):
            raise ValueError("different experiment")
    for tag in ("picks", "wins"):
        if docs[tag]["files"] != report["files"]:
            raise ValueError("different cohort")
    for key in ("full", "binary", "wide"):
        proof = docs[key + "-proof"]
        cases = docs[key + "-cases"]
        if (
            proof["data"] != report["files"][key]
            or proof["actor"] != report["locks"][key]
            or proof["source"] != digest(Path("g86_proof.py"))
            or cases["code"] != digest(Path("g86_cases.py"))
            or cases["source"] != report["files"][key]
            or cases["graph"] != digest(Path("knowledge/graph.json"))
        ):
            raise ValueError("different replays")
    for tag in ("audit", "signal", "picks", "wins", "conflict", "elite"):
        if docs[tag]["source"] != digest(Path("g86_" + tag + ".py")):
            raise ValueError("analysis changed")
    for tag in ("audit", "signal"):
        if any(docs[tag][name] != report[name] for name in ("fights", "panel")):
            raise ValueError("diagnostic dataset changed")
    conflict = docs["conflict"]
    if (
        docs["panel"]["source"]["code"] != digest(Path("g86_panel.py"))
        or docs["fights"]["code"] != digest(Path("g86_fights.py"))
        or docs["audit"]["elite"] != report["elite"]
        or docs["elite"]["record"] != report["files"]["rank"]
        or conflict["panel"] != report["panel"]
        or conflict["full_data"] != report["files"]["full"]
        or conflict["data"] != report["files"]["rank"]
        or any(report["locks"][k] != v for k, v in conflict["actors"].items())
        or docs["effect"]["actor_records"] != report["files"]["full"]
    ):
        raise ValueError("unverified source")
    extra = [
        str(p)
        for k, p in sorted(paths.items())
        if k not in {"audit", "usage", "choices"}
    ]
    archive(
        g86_eval,
        86,
        GUIDE,
        [*extra, "GRAPH86.md", "g86_policy.py", "g86_train.py"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
