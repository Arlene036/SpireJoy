"""Verify the archived policy, provenance and held-menu results before offline replay."""

import json
from pathlib import Path

import torch

import g120_effects as effects
import g120_fit as fit
import g120_intervention as intervention
import g120_margin as margin
import g120_rewards as rewards
import g120_signal as signal
import g120_tail as suite
from g54_release import archive
from g101_runner import BIN
from g111_release import verify
from g120_report import ACTORS, result
from g120_train import validate
from v8_collect import digest

GUIDE = """# Scratch 120 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行。下面的命令不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 291100000 --model binary
uv run --no-project python play.py Ironclad 291100000 --model practice
uv run --no-project python play.py Silent 291100000 --model parent
uv run --no-project python play.py Silent 291100000 --model build_only
uv run --no-project python play.py Silent 291100000 --model combat_only
uv run --no-project python play.py Silent 291100000 --model joint --trace trace.json
~~~

默认 joint 追加训练了两座塔。parent 是由本项目从随机初始化训练到第 200 批的策略。build_only 与 combat_only 分别只更新构筑和战斗的专属层。三个对照 binary、practice、bridge 训练到第 128 批。off 与 boost 调整推理时的图谱系数，raw 关闭战斗搜索。tail 是独立的探索性战斗训练对照。complete_j 是规则评分，不能推算真人体验。命令中的 --trace 可选。请使用新文件名。详见 README.md。
"""


def load(s):
    return json.loads(result(s).read_text())


def main():
    torch.set_num_threads(1)
    if suite.validate() != load("-tail"):
        raise ValueError("unverified exploratory update")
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
    if load("-training") != validate() or load("-signal") != signal.report():
        raise ValueError("changed training data")
    if load("-rewards") != rewards.report():
        raise ValueError("bad target attribution")
    if load("-margin") != margin.report():
        raise ValueError("bad margins")
    if load("-intervention") != intervention.report():
        raise ValueError("invalid intervention")
    if load("-fit") != fit.report() or load("-effects") != effects.report():
        raise ValueError("changed menu estimates")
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
        version=120,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "GRAPH120.md",
            "test_graph120.py",
            "joyrm/earned111.py",
            *sorted(Path(".").glob("g120_*.py")),
            *(
                result("-" + x)
                for x in (
                    "training",
                    "graph",
                    "cross",
                    "effects",
                    "fit",
                    "intervention",
                    "rewards",
                    "margin",
                    "signal",
                    "tail",
                    *(k + "-receipts" for k in ACTORS),
                )
            ),
        ],
    )


if __name__ == "__main__":
    main()
