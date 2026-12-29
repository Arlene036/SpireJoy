"""Archive the validated actors. Replay an opening per actor and hero from the zip."""

import json
from pathlib import Path

import g92_eval
from g54_release import archive
from g92_mix import BIN
from g92_play import ARMS, stamp
from v8_collect import digest

GUIDE = """# Scratch 92 · 两阶段离线研究包

适用于 Apple Silicon 的 macOS。解压后在目录内运行，不连接游戏。
默认 full 使用自训两阶段策略、构筑图谱和战斗搜索。报告见 GRAPH92.md。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 225100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 225100000 --model practice
uv run --no-project python play.py Silent 225100000 --model binary
~~~

- binary 为纯胜负，base 只完成爽感预训练，shared 为常规战斗自蒸馏。
- practice 加强了出牌间排序训练，full 还换入第三幕起点。
- 后缀 _net 关闭战斗搜索。rank 只让搜索决定出哪张牌和目标，family 只让搜索决定总出牌概率和其他动作。search 将战斗网络打分置零。
- off 和 boost 只改 full 的推理图谱强度。
- --trace 需要新文件名。complete_j 是独立规则模型算出的整局分数，败局也保留。
"""


def main():
    root = Path("results")
    paths = {p.stem[8:]: p for p in root.glob("graph92-*.json")}
    report = json.loads((root / "graph92.json").read_text())
    if set(paths) != {
        "followup",
        "audit",
        "usage",
        "choices",
        "exam",
        "reach",
        "full-receipts",
        "shared-receipts",
        "binary-receipts",
        "practice-receipts",
    }:
        raise ValueError(set(paths))
    docs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    if (
        report["source"] != digest(Path("g92_report.py"))
        or any(digest(Path(f)) != v for f, v in report["analyses"].items())
        or report["picks"] != digest(paths["choices"])
        or docs["choices"]["files"] != report["files"]
        or report["locks"] != {k: stamp(k) for k in ARMS}
        or docs["reach"]["plan"] != digest(root / "graph92-plan.json.gz")
        or any(
            docs[k]["source"] != digest(Path(f"g92_{name}.py"))
            for k, name in (("audit", "audit"), ("exam", "exam"), ("reach", "schedule"))
        )
    ):
        raise ValueError("different experiment")
    for k in ("binary", "shared", "practice", "full"):
        r = docs[k + "-receipts"]
        if (
            r["source"] != digest(Path("g92_cases.py"))
            or r["tracker"] != digest(Path("g91_receipts.py"))
            or r["data"] != report["files"][k]
            or r["actor"] != stamp(k)
            or r["panel"] != digest(root / "graph15.json")
        ):
            raise ValueError("unverified replay")
    cases = docs["followup"]
    if (
        cases["source"] != digest(Path("g92_followup.py"))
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
        g92_eval,
        92,
        GUIDE,
        [
            *extra,
            "GRAPH92.md",
            "results/graph15.json",
            "results/graph92-plan.json.gz",
            *(str(p) for p in sorted(Path(".").glob("g92_*.py"))),
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
