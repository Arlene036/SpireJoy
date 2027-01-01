"""Verify the archived policy, provenance and held-menu results before offline replay."""

import json
from pathlib import Path

import torch

import g122_credit as credit
import g122_diagnostic as diagnostic
import g122_focus as focus
import g122_focushold as assess
import g122_graphfit as graphfit
import g122_hold as hold
import g122_plus as suite
import g122_train as train
import g122_transfer as transfer
import g122_varied as varied
from g54_release import archive
from g111_release import verify
from g121_publish import portable
from g122_report import ACTORS, result
from g122_runner import BIN
from v8_collect import digest

GUIDE = """# Scratch 122 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行。下面的命令不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 297100000 --model binary
uv run --no-project python play.py Ironclad 297100000 --model practice
uv run --no-project python play.py Silent 297100000 --model parent
uv run --no-project python play.py Silent 297100000 --model build_only
uv run --no-project python play.py Silent 297100000 --model combat_only
uv run --no-project python play.py Silent 297100000 --model joint --trace trace.json
~~~

默认 joint 包含追加训练的构筑和战斗模块及按模拟分歧调节的搜索。parent 来自本项目随机初始化后的第 200 批。build_only 和 combat_only 分别启用构筑或战斗更新。binary 和 practice 各 128 批，分别使用纯胜负与两阶段奖励。sequence 和 varied 只替换战斗网络，后者训练时对搜索随机化。focus 用同一入口胜战间的规则分差异追加权重。gain 和 uniform 只调整搜索系数。off 和 boost 在 joint 基础上调整图谱强度。complete_j 是规则评分。此包仅供离线研究。
"""


def load(s):
    return json.loads(result(s).read_text())


def validate_training(tag):
    doc = load(tag)
    if doc["source"] != portable(train.origin()) or doc["artifacts"] != train.verify():
        raise ValueError("changed training inputs or weights")
    if doc["calibration"] != json.loads(train.CAL.read_text()):
        raise ValueError("changed gains")


def main():
    torch.set_num_threads(1)
    validate_training("-training")
    with focus.binding():
        validate_training("-focus")
    if load("-focushold") != assess.report():
        raise ValueError("changed focus hold")
    with varied.binding():
        validate_training("-varied")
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
    if load("-entrytest") != hold.report() or load("-diagnostic") != portable(
        diagnostic.report()
    ):
        raise ValueError("bad entry estimates")
    if load("-credit") != credit.report():
        raise ValueError("changed initial derivative")
    if load("-graphfit") != graphfit.report():
        raise ValueError("changed draft predictions")
    if load("-transfer") != transfer.report():
        raise ValueError("bad menu estimates")
    opp = load("-opportunity")
    if opp["code"] != digest(Path("g122_opportunity.py")) or any(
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
        version=122,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "GRAPH122.md",
            "GRAPH122_SALT.md",
            "GRAPH122_FOCUS.md",
            "test_graph122.py",
            "joyrm/earned111.py",
            *sorted(Path(".").glob("g122_*.py")),
            *(
                result("-" + x)
                for x in (
                    "training",
                    "graph",
                    "cross",
                    "varied",
                    "focus",
                    "focushold",
                    "entrytest",
                    "transfer",
                    "graphfit",
                    "credit",
                    "opportunity",
                    "diagnostic",
                    *(k + "-receipts" for k in ACTORS),
                )
            ),
        ],
    )


if __name__ == "__main__":
    main()
