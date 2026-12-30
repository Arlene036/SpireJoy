"""Archive the validated actors. Replay an opening per actor and hero from the zip."""

import json
from pathlib import Path

import g93_eval
from g54_release import archive
from g92_mix import BIN
from g93_play import ARMS, stamp
from v8_collect import digest

GUIDE = """# Scratch 93 · 两阶段离线研究包

适用于 Apple Silicon 的 macOS。解压后在目录内运行，不连接游戏。
默认 full 使用自训两阶段策略、构筑图谱和战斗搜索。报告见 GRAPH93.md。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 227100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 227100000 --model practice
uv run --no-project python play.py Silent 227100000 --model binary
~~~

- binary 为纯胜负，base 只完成爽感预训练，shared 为常规战斗自蒸馏。
- plain 每批做 48 次全动作 KL，practice 额外学习出牌之间的排序。full 加入同局面抓牌后生存差的辅助损失。
- 后缀 _net 关闭战斗搜索。unplug 在微调和推理时均关闭图谱。enabled 只在推理时重新启用。practice_off 只关闭 practice 的推理图谱。
- off 和 boost 只改 full 的推理图谱强度。
- --trace 需要新文件名。complete_j 是独立规则模型算出的整局分数，败局也保留。
"""


def main():
    root = Path("results")
    paths = {p.stem[8:]: p for p in root.glob("graph93-*.json")}
    report = json.loads((root / "graph93.json").read_text())
    if set(paths) != {
        "followup",
        "practice-rescue",
        "full-rescue",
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
        report["source"] != digest(Path("g93_report.py"))
        or any(digest(Path(f)) != v for f, v in report["analyses"].items())
        or report["picks"] != digest(paths["choices"])
        or docs["choices"]["files"] != report["files"]
        or report["locks"] != {k: stamp(k) for k in ARMS}
        or any(
            docs[k]["source"] != digest(Path(f"g93_{name}.py"))
            for k, name in (("audit", "audit"), ("exam", "exam"))
        )
    ):
        raise ValueError("different experiment")
    for k in ("binary", "practice", "full"):
        r = docs[k + "-receipts"]
        if (
            r["source"] != digest(Path("g93_cases.py"))
            or r["tracker"] != digest(Path("g91_receipts.py"))
            or r["data"] != report["files"][k]
            or r["actor"] != stamp(k)
            or r["panel"] != digest(root / "graph15.json")
        ):
            raise ValueError("unverified replay")
    for k in ("practice", "full"):
        rescue = docs[k + "-rescue"]
        if (
            rescue["source"] != digest(Path("g93_rescue.py"))
            or rescue["actor"] != stamp(k)
            or rescue["data"] != report["files"][k]
            or any(
                r["failed"] != report[h]["cells"][k]["sums"]["pass1_only"]
                or sum(r["status"].values()) + r["caps"] != r["failed"]
                for h, r in rescue["heroes"].items()
            )
        ):
            raise ValueError("incomplete rescue audit")
    cases = docs["followup"]
    if (
        cases["source"] != digest(Path("g93_followup.py"))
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
        g93_eval,
        93,
        GUIDE,
        [
            *extra,
            "GRAPH93.md",
            "results/graph15.json",
            *(str(p) for p in sorted(Path(".").glob("g93_*.py"))),
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
