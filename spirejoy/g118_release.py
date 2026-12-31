"""Verify the archived policy, provenance and held-menu results before offline replay."""

import json
from pathlib import Path

import torch

import g118_effects as effects
import g118_play as suite
from g54_release import archive
from g101_runner import BIN
from g111_release import verify
from g116_activation import FIELDS, QUESTIONS, N, summarize
from g118_activation import NEW as POSTHOC
from g118_curve import verify as verify_curve
from g118_proof import validate
from g118_report import ACTORS, result
from g118_split import report as split
from v8_collect import digest

GUIDE = """# Scratch 118 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行。下面的命令不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 285100000 --model binary
uv run --no-project python play.py Ironclad 285100000 --model practice
uv run --no-project python play.py Silent 285100000 --model parent
uv run --no-project python play.py Silent 285100000 --model terminal
uv run --no-project python play.py Silent 285100000 --model upstream
uv run --no-project python play.py Silent 285100000 --model imitate
uv run --no-project python play.py Silent 285100000 --model joint --trace trace.json
~~~

默认 joint 用来复核联合实验。binary、practice、bridge 都是从随机起点训练的第 128 批对照。parent 是自训的第 176 批。terminal 与 upstream 只在此基础上更新构筑参数，分别使用整局信号和混合信号。imitate 和 joint 都从 parent 接续到第 200 批，joint 额外加入以混合信号训练的抓牌步骤。build_only 和 combat_only 分别只替换 parent 的构筑或战斗导出。raw 关闭 joint 的战斗搜索，off 与 boost 调整推理图谱权重。complete_j 为终局规则分，无法代表真人评价。详见 README.md。
"""


def load(s):
    return json.loads(result(s).read_text())


def main():
    torch.set_num_threads(1)
    r = load("")
    actors = {k: suite.stamp(k) for k in suite.ARMS}
    if r["locks"] != actors or set(actors) != set(r["files"]):
        raise ValueError("actor mismatch")
    verify(r["code"])
    verify_curve()
    verify(r["analyses"])
    verify(load("-graph")["files"])
    verify(load("-audit")["dependencies"])
    for tag, value in r["tables"].items():
        if digest(result("-choices" if tag == "picks" else "-" + tag)) != value:
            raise ValueError("different table " + tag)
    if load("-training") != validate() or load("-split") != split():
        raise ValueError("changed training or paired splits")
    if load("-effects") != {
        **effects.binding(),
        "hold": effects.test("hold"),
        "train": effects.test("train"),
    }:
        raise ValueError("changed menu estimates")
    witness = load("-witness")
    if witness["data"] != digest(suite.BASE / "train/complete.json") or witness[
        "source"
    ] != digest(Path("g118_witness.py")):
        raise ValueError("different training data")
    for k in ACTORS:
        q = load(f"-{k}-receipts")
        verify(q["dependencies"])
        if (
            q["actor"] != actors[k]
            or q["data"] != r["files"][k]
            or q["source"] != digest(Path("g111_receipts.py"))
        ):
            raise ValueError("unverified natural trajectories")
    ab = load("-activation")
    if (
        ab["fields"] != list(FIELDS)
        or ab["reps"] != N
        or set(ab["actors"]) != set(POSTHOC)
    ):
        raise ValueError("unmatched play-now comparison")
    for k, data in ab["actors"].items():
        if (
            data["code"] != digest(Path("g116_activation.py"))
            or data["data"] != r["files"][k]
            or data["weights"] != actors[k]["source"]
            or data["summary"]
            != {
                q: summarize([row for row in data["rows"] if row["card"] == q])
                for q in QUESTIONS
            }
        ):
            raise ValueError("unverified play-now evidence")
    archive(
        study=suite,
        version=118,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "GRAPH118.md",
            "test_graph118.py",
            "joyrm/earned111.py",
            *sorted(Path(".").glob("g118_*.py")),
            *(
                result("-" + x)
                for x in (
                    "training",
                    "graph",
                    "cross",
                    "effects",
                    "witness",
                    "activation",
                    "split",
                    "curve",
                    *(k + "-receipts" for k in ACTORS),
                )
            ),
        ],
    )


if __name__ == "__main__":
    main()
