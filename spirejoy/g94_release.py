"""Archive the validated actors. Replay an opening per actor and hero from the zip."""

import json
from pathlib import Path

import g94_eval
from g54_release import archive
from g92_mix import BIN
from g94_first import signature
from g94_play import ARMS, STUDENTS, stamp
from v8_collect import digest

GUIDE = """# Scratch 94 · 两阶段离线研究包

适用于 Apple Silicon 的 macOS。解压后在目录内运行，不连接游戏。
默认 full 使用自训两阶段策略、构筑图谱和战斗搜索。报告见 GRAPH94.md。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 229100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 229100000 --model practice
uv run --no-project python play.py Silent 229100000 --model binary
~~~

- binary 只用通关回报，base 只有爽感预训练。practice 用四条路线训练，wide 和 full 用十条。前两组只从打赢的战斗自蒸馏，full 同时使用战败记录。
- 上面五组默认每动作试十条当前回合路线。后缀 _four 改成四条，_net 关闭搜索。
- off 和 boost 只改 full 的推理图谱强度。
- --trace 需要新文件名。complete_j 是独立规则模型算出的整局分数，败局也保留。
"""


def main():
    root = Path("results")
    paths = {p.stem[8:]: p for p in root.glob("graph94-*.json")}
    report = json.loads((root / "graph94.json").read_text())
    if set(paths) != {
        "followup",
        "first",
        "swap",
        "wide-receipts",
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
        report["source"] != digest(Path("g94_report.py"))
        or any(digest(Path(f)) != v for f, v in report["analyses"].items())
        or report["picks"] != digest(paths["choices"])
        or docs["choices"]["files"] != report["files"]
        or report["locks"] != {k: stamp(k) for k in ARMS}
        or any(
            docs[k]["source"] != digest(Path(f"g94_{name}.py"))
            for k, name in (("audit", "audit"), ("exam", "exam"))
        )
    ):
        raise ValueError("different experiment")
    for k in ("binary", "practice", "wide", "full"):
        r = docs[k + "-receipts"]
        if (
            r["source"] != digest(Path("g94_cases.py"))
            or r["contrast"] != digest(Path("g94_burst.py"))
            or r["tracker"] != digest(Path("g91_receipts.py"))
            or r["data"] != report["files"][k]
            or r["actor"] != stamp(k)
            or r["panel"] != digest(root / "graph15.json")
        ):
            raise ValueError("unverified replay")
    swap = docs["swap"]["lock"]
    if (
        swap["source"] != digest(Path("g94_swap.py"))
        or swap["plan"] != digest(Path("GRAPH94_SWAP.md"))
        or any(
            swap["inputs"][k] != report["files"][k] or swap["actors"][k] != stamp(k)
            for k in ("practice", "full")
        )
    ):
        raise ValueError("wrong crossover")
    first = docs["first"]
    if any(first[k] != v for k, v in signature().items()) or first["actors"] != {
        k: stamp(k) for k in STUDENTS
    }:
        raise ValueError("stale hand panel")
    cases = docs["followup"]
    if (
        cases["source"] != digest(Path("g94_followup.py"))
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
        g94_eval,
        94,
        GUIDE,
        [
            *extra,
            "GRAPH94.md",
            "GRAPH94_SWAP.md",
            "results/graph15.json",
            *(str(p) for p in sorted(Path(".").glob("g94_*.py"))),
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
