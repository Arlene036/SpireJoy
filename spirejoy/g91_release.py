"""Package trained scratch policies, matching controls and verified summary tables."""

import json
from pathlib import Path

import g91_eval
from g54_release import archive
from g91_mix import BIN
from g91_play import ARMS, stamp
from v8_collect import digest

GUIDE = """# Scratch 91 · 离线研究包

Apple Silicon 的 macOS。在解压目录运行，不连接游戏。
默认的 full 是带有共享层战斗自训练和局部战斗辅助项的两阶段策略。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 223100000 --model full --trace trace.json
uv run --no-project python play.py Ironclad 223100000 --model shared
uv run --no-project python play.py Silent 223100000 --model binary
~~~

base 为只用爽感的第一阶段。binary 为纯胜负。prior 是限制在战斗塔的自训练。
shared 将同样的信号传至共享层。full 额外比较同状态分叉后的当战结果与联动。
_net 关闭战斗搜索，_retain 延迟第一回合的路线筛选。
off 和 boost 仅改变推理时图谱强度。search 保留 full 的构筑和搜索，战斗网络分数置零。
--trace 需使用新文件名。complete_j 是包括败局在内的整局规则均分。
"""


def main():
    root = Path("results")
    paths = {p.stem[8:]: p for p in root.glob("graph91-*.json")}
    report = json.loads((root / "graph91.json").read_text())
    if set(paths) != {
        "audit",
        "gap",
        "usage",
        "choices",
        "retain",
        "exam",
        "stress",
        "full-receipts",
        "prior-receipts",
        "binary-receipts",
    }:
        raise ValueError(set(paths))
    docs = {k: json.loads(v.read_text()) for k, v in paths.items()}
    if (
        report["source"] != digest(Path("g91_report.py"))
        or report["picks"] != digest(paths["choices"])
        or docs["choices"]["files"] != report["files"]
        or report["locks"] != {k: stamp(k) for k in ARMS}
        or docs["stress"]["panel"] != digest(paths["exam"])
        or docs["retain"]["runner"] != stamp("prior_retain")
    ):
        raise ValueError("changed experiment")
    for tag in ("audit", "retain", "exam", "stress", "gap"):
        if docs[tag]["source"] != digest(Path(f"g91_{tag}.py")):
            raise ValueError("stale source")
    if docs["gap"]["panel"] != docs["audit"]["panel"] or any(
        report["locks"][k] != entry for k, entry in docs["gap"]["models"].items()
    ):
        raise ValueError("different graph comparison")
    for k in ("prior", "full", "binary"):
        x = docs[k + "-receipts"]
        if (
            x["source"] != digest(Path("g91_receipts.py"))
            or x["data"] != report["files"][k]
            or x["actor"] != stamp(k)
        ):
            raise ValueError("stale case replay")
    for k, item in docs["exam"]["locks"].items():
        if item != stamp(k.replace("_cold", "_net")):
            raise ValueError("changed boss policy")
    extra = [
        str(p)
        for k, p in sorted(paths.items())
        if k not in {"audit", "usage", "choices"}
    ]
    archive(
        g91_eval,
        91,
        GUIDE,
        [
            *extra,
            "results/graph15.json",
            *(str(p) for p in sorted(Path(".").glob("g91_*.py"))),
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
