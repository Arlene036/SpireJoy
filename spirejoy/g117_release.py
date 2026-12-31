"""Check source, trial and actor digests before independently replaying the package."""

import json
from pathlib import Path

import g117_cross as cross
import g117_play as suite
from g54_release import archive
from g101_runner import BIN
from g111_release import verify
from g116_activation import FIELDS, QUESTIONS, N, summarize
from g117_bankstats import report as bank
from g117_compare import report as compare
from g117_forks import report as forks
from g117_proof import validate
from g117_report import result
from g117_rewind import report as rewind
from v8_collect import digest

GUIDE = """# Scratch 117 · 离线实验包

适用于 Apple Silicon macOS。解压后在目录内运行。以下命令不会连接游戏。需要保存轨迹时请提供新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 282100000 --model binary
uv run --no-project python play.py Ironclad 282100000 --model practice
uv run --no-project python play.py Silent 282100000 --model parent
uv run --no-project python play.py Silent 282100000 --model imitate
uv run --no-project python play.py Silent 282100000 --model rescue --trace trace.json
~~~

默认 rescue 供复查实验。它与 imitate 都是从自训第 176 批 parent 接续到第 200 批的版本。rescue 增加同战斗不同续局的相对回报。binary、practice、bridge 是第 128 批纯胜负、两阶段和延后引入爽感的对照。后缀 _net 关闭战斗搜索。off 和 boost 调整 rescue 推理时的图谱权重。saving 和 save_ref 分别调整 rescue 与 imitate 的战斗温度和药水试算。build_only 与 combat_only 分别只换用 rescue 的构筑或战斗导出，另一侧保持 parent。complete_j 是规则评分，不代表真人评价。此包仅用于研究。
"""


def load(s):
    return json.loads(result(s).read_text())


def main():
    r = load("")
    actors = {k: suite.stamp(k) for k in suite.ARMS}
    if r["locks"] != actors or set(actors) != set(r["files"]):
        raise ValueError("actor mismatch")
    verify(r["code"])
    verify(r["analyses"])
    verify(load("-graph")["files"])
    verify(load("-audit")["dependencies"])
    for tag, key in [
        ("-audit", "audit"),
        ("-training", "training"),
        ("-choices", "picks"),
        ("-usage", "usage"),
    ]:
        if digest(result(tag)) != r[key]:
            raise ValueError("unmatched table")
    if load("-training") != validate() or load("-forks") != forks():
        raise ValueError("changed training or decisions")
    if load("-bank") != bank() or load("-rewind") != rewind():
        raise ValueError("changed training diagnostics")
    signal = load("-signal")
    if (
        load("-encounters") != compare()
        or signal["source"] != digest(Path("g117_signal.py"))
        or signal["actors"] != {k: actors[k]["source"] for k in ("parent", *suite.NEW)}
    ):
        raise ValueError("changed evaluator")
    for k in suite.NEW:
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
        or set(ab["actors"]) != set(suite.NEW)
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
    if load("-cross") != cross.report():
        raise ValueError("changed swap analysis")
    archive(
        checkpoints=cross.checkpoints(),
        study=suite,
        version=117,
        guide=GUIDE,
        primary="rescue",
        binary=BIN,
        extra=[
            "GRAPH117.md",
            "test_graph117.py",
            "joyrm/earned111.py",
            *sorted(Path(".").glob("g117_*.py")),
            *(
                result("-" + x)
                for x in (
                    "training",
                    "graph",
                    "encounters",
                    "forks",
                    "signal",
                    "rewind",
                    "cross",
                    "bank",
                    "activation",
                    "rescue-receipts",
                    "imitate-receipts",
                )
            ),
        ],
    )


if __name__ == "__main__":
    main()
