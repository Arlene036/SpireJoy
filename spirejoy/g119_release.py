"""Verify the archived policy, provenance and held-menu results before offline replay."""

import json
from pathlib import Path

import torch

import g119_effects as effects
import g119_fit as fit
import g119_play as suite
from g54_release import archive
from g101_runner import BIN
from g111_release import verify
from g116_activation import FIELDS, QUESTIONS, N, summarize
from g119_activation import NEW as POSTHOC
from g119_depth import report as depth
from g119_report import ACTORS, result
from g119_rollouts import report as conditional
from g119_train import validate
from v8_collect import digest

GUIDE = """# Scratch 119 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行。下面的命令不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 288100000 --model binary
uv run --no-project python play.py Ironclad 288100000 --model practice
uv run --no-project python play.py Silent 288100000 --model parent
uv run --no-project python play.py Silent 288100000 --model build_only
uv run --no-project python play.py Silent 288100000 --model combat_only
uv run --no-project python play.py Silent 288100000 --model joint --trace trace.json
~~~

默认 joint 追加训练了两座塔。parent 是由本项目从随机初始化训练到第 200 批的策略。build_only 与 combat_only 分别只更新构筑和战斗的专属层。三个对照 binary、practice、bridge 训练到第 128 批。off 与 boost 调整推理时的图谱系数，raw 关闭战斗搜索。complete_j 是规则评分，不能推算真人体验。命令中的 --trace 可选。请使用新文件名。详见 README.md。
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
    verify(r["analyses"])
    verify(load("-graph")["files"])
    verify(load("-audit")["dependencies"])
    for tag, value in r["tables"].items():
        if digest(result("-choices" if tag == "picks" else "-" + tag)) != value:
            raise ValueError("different table " + tag)
    if load("-training") != validate() or load("-rollouts") != conditional():
        raise ValueError("changed training or held runs")
    if load("-depth") != depth():
        raise ValueError("changed later execution probe")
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
        version=119,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "GRAPH119.md",
            "test_graph119.py",
            "joyrm/earned111.py",
            *sorted(Path(".").glob("g119_*.py")),
            *(
                result("-" + x)
                for x in (
                    "training",
                    "graph",
                    "cross",
                    "effects",
                    "fit",
                    "depth",
                    "activation",
                    "rollouts",
                    *(k + "-receipts" for k in ACTORS),
                )
            ),
        ],
    )


if __name__ == "__main__":
    main()
