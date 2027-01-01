"""Verify the archived policy, provenance and held-menu results before offline replay."""

import json
from pathlib import Path

import torch

import g123_ceiling as ceiling
import g123_credit as credit
import g123_graphfit as graphfit
import g123_hold as hold
import g123_late as late
import g123_play as suite
import g123_probe as probe
import g123_train as train
import g123_transfer as transfer
from g54_release import archive
from g111_release import verify
from g121_publish import portable
from g122_runner import BIN
from g123_report import ACTORS, result
from v8_collect import digest

GUIDE = """# Scratch 123 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行。下面的命令不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 299100000 --model binary
uv run --no-project python play.py Ironclad 299100000 --model practice
uv run --no-project python play.py Silent 299100000 --model parent
uv run --no-project python play.py Silent 299100000 --model build_only
uv run --no-project python play.py Silent 299100000 --model combat_only
uv run --no-project python play.py Silent 299100000 --model joint --trace trace.json
~~~

joint 同时包含构筑更新和强化同胜战差异的战斗更新。parent 为从零训练的第 200 批，build_only、combat_only 分别更新一塔。sequence 使用标准战斗目标。binary 和 practice 分别是 128 批的纯胜负和两阶段模型。off、boost 在 joint 推理时关闭图谱或用四倍图谱。complete_j 是规则评分。本包仅用于离线研究。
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
    if load("-ceiling") != ceiling.report():
        raise ValueError("threshold replay changed")
    if load("-probe") != probe.report():
        raise ValueError("changed probe results")
    if load("-late") != late.report():
        raise ValueError("changed late estimates")
    if load("-transfer") != transfer.report():
        raise ValueError("bad menu estimates")
    opp = load("-opportunity")
    if opp["code"] != digest(Path("g123_opportunity.py")) or any(
        opp[k]["source"] != r["files"][k] for k in ACTORS
    ):
        raise ValueError("changed opportunity inputs")
    for k in ACTORS:
        q = load(f"-{k}-receipts")
        verify(q["dependencies"])
        if (
            q["actor"] != actors[k]
            or q["data"] != r["files"][k]
            or q["source"] != digest(Path("g111_receipts.py"))
        ):
            raise ValueError("unverified natural trajectories")
    archive(
        study=suite,
        version=123,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "GRAPH123.md",
            "GRAPH123_PROBE.md",
            "test_graph123.py",
            "joyrm/earned111.py",
            *sorted(Path(".").glob("g123_*.py")),
            *(
                result("-" + x)
                for x in (
                    "training",
                    "graph",
                    "cross",
                    "entrytest",
                    "transfer",
                    "late",
                    "ceiling",
                    "probe",
                    "graphfit",
                    "credit",
                    "opportunity",
                    *(k + "-receipts" for k in ACTORS),
                )
            ),
        ],
    )


if __name__ == "__main__":
    main()
