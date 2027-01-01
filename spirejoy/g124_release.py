"""Verify the archived policy, provenance and held-menu results before offline replay."""

import json
from pathlib import Path

import torch

import audit124_hand as hand
import g124_cases as cases
import g124_credit as credit
import g124_graphfit as graphfit
import g124_hold as hold
import g124_learning as learning
import g124_lineage as lineage
import g124_play as suite
import g124_search as search
import g124_streak as streak
import g124_tail as tail
import g124_train as train
import g124_transfer as transfer
from g54_release import archive
from g111_release import verify
from g121_publish import portable
from g122_runner import BIN
from g124_report import ACTORS, result
from v8_collect import digest

GUIDE = """# Scratch 124 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行。下面的命令不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 301100000 --model binary
uv run --no-project python play.py Ironclad 301100000 --model practice
uv run --no-project python play.py Silent 301100000 --model parent
uv run --no-project python play.py Silent 301100000 --model build_only
uv run --no-project python play.py Silent 301100000 --model combat_only
uv run --no-project python play.py Silent 301100000 --model joint --trace trace.json
~~~

joint 使用后期评分，standard 使用原评分，二者使用完全相同的训练样本和更新步数。parent 是本轮更新前的自训模型。build_only 和 combat_only 分别更新一塔。binary 和 practice 分别为批次相同的纯胜负和两阶段对照。off 和 boost 在 joint 推理时关闭图谱或使用四倍图谱。complete_j 仍为全程规则均分。仅供离线研究。
"""


def load(s):
    return json.loads(result(s).read_text())


def validate_training(tag):
    doc = load(tag)
    if doc["source"] != portable(train.origin()) or doc["artifacts"] != train.verify():
        raise ValueError("changed training inputs or weights")


def main():
    torch.set_num_threads(1)
    validate_training("-training")
    r = load("")
    actors = {k: suite.stamp(k) for k in suite.ARMS}
    if r["locks"] != actors or set(actors) != set(r["files"]):
        raise ValueError("actor mismatch")
    verify(r["code"])
    verify(r["analyses"])
    verify(load("-graph")["files"])
    verify(load("-audit")["dependencies"])
    for tag, value in r["tables"].items():
        if digest(result("-choices" if tag == "picks" else "-" + tag)) != value:
            raise ValueError("different table " + tag)
    if load("-entrytest") != hold.report():
        raise ValueError("bad entry estimates")
    if load("-credit") != credit.report():
        raise ValueError("changed initial derivative")
    if load("-graphfit") != graphfit.report():
        raise ValueError("changed draft predictions")
    if load("-tail") != tail.report() or load("-search") != search.report():
        raise ValueError("changed diagnostics")
    if load("-lineage") != lineage.report():
        raise ValueError("changed lineage")
    if load("-streak") != streak.report():
        raise ValueError("changed score replay")
    if load("-cases") != cases.summary(cases.report()):
        raise ValueError("changed held cases")
    if load("-learning") != learning.report():
        raise ValueError("different graph fit")
    if load("-transfer") != transfer.report():
        raise ValueError("bad menu estimates")
    opp = load("-opportunity")
    if opp["code"] != digest(Path("g124_opportunity.py")) or any(
        opp[k]["source"] != r["files"][k] for k in ACTORS
    ):
        raise ValueError("changed opportunity inputs")
    for k in (*ACTORS, "standard"):
        q = load(f"-{k}-receipts")
        verify(q["dependencies"])
        if (
            q["actor"] != actors[k]
            or q["data"] != r["files"][k]
            or q["source"] != digest(Path("g111_receipts.py"))
        ):
            raise ValueError("unverified natural trajectories")
    if load("-hands") != hand.report():
        raise ValueError("different combat interventions")
    archive(
        study=suite,
        version=124,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "GRAPH124.md",
            "joyrm/tail124.py",
            "joyrm/streak124.py",
            "audit124_hand.py",
            "test_audit124_hand.py",
            result("-hands"),
            "test_graph124.py",
            "joyrm/earned111.py",
            *sorted(Path(".").glob("g124_*.py")),
            *(
                result("-" + x)
                for x in (
                    "training",
                    "graph",
                    "cross",
                    "entrytest",
                    "transfer",
                    "tail",
                    "search",
                    "graphfit",
                    "credit",
                    "learning",
                    "cases",
                    "streak",
                    "lineage",
                    "opportunity",
                    *(k + "-receipts" for k in (*ACTORS, "standard")),
                )
            ),
        ],
    )


if __name__ == "__main__":
    main()
