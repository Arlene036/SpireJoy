"""Archive the validated actors. Replay an opening per actor and hero from the zip."""

import json
from pathlib import Path

import g96_eval
from g54_release import archive
from g92_mix import BIN
from g96_play import ARMS, stamp
from v8_collect import digest

GUIDE = """# Scratch 96 · 两阶段离线研究包

适用于 Apple Silicon 的 macOS。解压后在目录内运行，不连接游戏。
默认 full 使用自训两阶段策略、构筑图谱和战斗搜索。报告见 GRAPH96.md。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 235100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 235100000 --model practice
uv run --no-project python play.py Silent 235100000 --model binary
~~~

- binary 仅通关回报。base 停在自训的爽感阶段。practice 从打赢的战斗蒸馏。mixed 与 full 从相同后期决策起点学习。mixed 按搜索条件分组打乱顺序，full 优先练习更深的局面。
- 标准推理每个战斗选项尝试四条回合路线。后缀 _net 关闭战斗搜索。
- off 和 boost 只改 full 的推理图谱强度。
- --trace 需要新文件名。complete_j 是独立规则模型算出的整局分数，败局也保留。
"""


def main():
    root = Path("results")
    paths = {p.stem[8:]: p for p in root.glob("graph96-*.json")}
    report = json.loads((root / "graph96.json").read_text())
    if set(paths) != {
        "followup",
        "reach",
        "alignment",
        "targets",
        "retest",
        "handoff",
        "context",
        "mixed-receipts",
        "audit",
        "usage",
        "choices",
        "exam",
        "full-receipts",
        "binary-receipts",
        "practice-receipts",
    }:
        raise ValueError(set(paths))
    docs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    if (
        report["source"] != digest(Path("g96_report.py"))
        or any(digest(Path(f)) != v for f, v in report["analyses"].items())
        or report["picks"] != digest(paths["choices"])
        or docs["choices"]["files"] != report["files"]
        or report["locks"] != {k: stamp(k) for k in ARMS}
        or any(
            docs[k]["source"] != digest(Path(f"g96_{name}.py"))
            for k, name in (("audit", "audit"), ("exam", "exam"))
        )
    ):
        raise ValueError("different experiment")
    for k in ("binary", "practice", "mixed", "full"):
        r = docs[k + "-receipts"]
        if (
            r["source"] != digest(Path("g96_cases.py"))
            or r["observer"] != digest(Path("g95_cases.py"))
            or r["reader"] != digest(Path("g94_cases.py"))
            or r["effects"] != digest(Path("g88_chain.py"))
            or r["contrast"] != digest(Path("g94_burst.py"))
            or r["tracker"] != digest(Path("g91_receipts.py"))
            or r["data"] != report["files"][k]
            or r["actor"] != stamp(k)
            or r["panel"] != digest(root / "graph15.json")
        ):
            raise ValueError("unverified replay")
    if any(digest(Path(f)) != v for f, v in docs["audit"]["dependencies"].items()):
        raise ValueError("stale audit dependency")
    if (
        docs["context"]["source"] != digest(Path("g96_context.py"))
        or docs["context"]["panel"] != digest(root / "graph89-panel.json")
        or any(v != stamp(k) for k, v in docs["context"]["actors"].items())
    ):
        raise ValueError("invalid context panel")
    align = docs["alignment"]
    if (
        docs["context"]["method"] != digest(Path("g95_context.py"))
        or align["source"] != digest(Path("g96_graph.py"))
        or any(a != stamp(k) for k, a in align["actors"].items())
        or any(
            align["logs"][k] != report["training"][k]["log"] for k in ("mixed", "full")
        )
        or align["plans"] != docs["reach"]["plans"]
        or digest(paths["reach"]) != report["reach"]
    ):
        raise ValueError("stale graph audit")
    for name in ("retest", "handoff"):
        doc = docs[name]
        if doc["source"] != digest(Path(f"g96_{name}.py")) or any(
            a != stamp(k) for k, a in doc["actors"].items()
        ):
            raise ValueError("wrong replay actor")
    if (
        docs["retest"]["logs"] != align["logs"]
        or docs["handoff"]["parents"] != report["files"]["practice"]
    ):
        raise ValueError("wrong parent recording")
    for k, entries in docs["retest"]["rows"].items():
        expected = sum(
            c["any_win"]
            for label, c in report["training"][k]["fork_signal"].items()
            if label.split("/")[-1] in ("middle", "late")
        )
        if len(entries) != expected or any(
            row[a]["caps"] for row in entries for a in (k, "practice")
        ):
            raise ValueError("incomplete re-test")
    if (
        docs["targets"]["source"] != digest(Path("g96_targets.py"))
        or docs["targets"]["logs"] != align["logs"]
    ):
        raise ValueError("wrong target audit")
    cases = docs["followup"]
    if (
        cases["source"] != digest(Path("g96_followup.py"))
        or cases["reader_examples"] != digest(Path("g94_examples.py"))
        or len(cases["examples"])
        != cases["actors"]["full"]["cards"]["MASTER_PLANNER"]["picked_runs"]
        or cases["reader"] != digest(Path("g92_followup.py"))
        or cases["branch"] != digest(Path("g90_recheck.py"))
        or set(cases["actors"]) != {"practice", "full"}
    ):
        raise ValueError("stale deployment-free probe")
    for k, v in cases["actors"].items():
        if v["actor"] != stamp(k) or v["data"] != report["files"][k]:
            raise ValueError("wrong follow-up policy")
        for t, record in v["cards"].items():
            if record["picked_runs"] != docs[k + "-receipts"]["heroes"]["Silent"][
                t
            ].get("runs", 0):
                raise ValueError("missed natural pickups")
    for k, entry in docs["exam"]["locks"].items():
        if entry != stamp(k.replace("_cold", "_net")):
            raise ValueError("changed boss policy")
    extra = [
        str(p)
        for k, p in sorted(paths.items())
        if k not in {"audit", "usage", "choices"}
    ]
    archive(
        g96_eval,
        96,
        GUIDE,
        [
            *extra,
            "GRAPH96.md",
            "results/graph15.json",
            *(str(p) for p in sorted(Path(".").glob("g96_*.py"))),
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
