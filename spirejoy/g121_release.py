"""Verify the archived policy, provenance and held-menu results before offline replay."""

import json
from pathlib import Path

import torch

import g121_bias as bias
import g121_effects as effects
import g121_entrytest as entrytest
import g121_extend as extend
import g121_fit as fit
import g121_late as suite
import g121_proof as proof
import g121_signal as signal
from g54_release import archive
from g101_runner import BIN
from g111_release import verify
from g121_bank import BASE
from g121_publish import portable
from g121_report import ACTORS, result
from g121_train import validate
from v8_collect import digest

GUIDE = """# Scratch 121 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行。下面的命令不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 294100000 --model binary
uv run --no-project python play.py Ironclad 294100000 --model practice
uv run --no-project python play.py Silent 294100000 --model parent
uv run --no-project python play.py Silent 294100000 --model build_only
uv run --no-project python play.py Silent 294100000 --model combat_only
uv run --no-project python play.py Silent 294100000 --model joint --trace trace.json
~~~

默认 joint 追加训练了两座塔。parent 是由本项目从随机初始化训练到第 200 批的策略。build_only 与 combat_only 分别只更新构筑和战斗的专属层。binary 和 practice 共 128 批，分别使用纯胜负与两阶段奖励。kl 与 joint 共用相同批次，joint 额外学习同一局面中选项的相对优劣。off 与 boost 调整推理时的图谱系数。no_win 与 finals 只在战斗训练里换入部分第三幕样本，分别关闭和开启这些样本中的终局通关项。complete_j 是规则代理。此包不具备稳定通关能力，详见 README.md。
"""


def load(s):
    return json.loads(result(s).read_text())


def main():
    torch.set_num_threads(1)
    if portable(suite.validate()) != load("-curriculum"):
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
    if load("-training") != portable(validate()) or load("-signal") != signal.report():
        raise ValueError("changed training data")
    if (
        load("-entrytest") != entrytest.report()
        or load("-extend") != extend.summarize()
    ):
        raise ValueError("bad late estimates")
    if load("-bias") != bias.report():
        raise ValueError("bad search reweighting")
    doc = load("-proof")
    if doc["code"] != digest(Path(proof.__file__)) or any(
        doc[k]["ledger"] != digest(BASE / k / "complete.json")
        for k in ("late", "boss", "fresh")
    ):
        raise ValueError("unverified proof")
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
        version=121,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "GRAPH121.md",
            "GRAPH121_LATE.md",
            "test_graph121.py",
            "joyrm/earned111.py",
            *sorted(Path(".").glob("g121_*.py")),
            *(
                result("-" + x)
                for x in (
                    "training",
                    "graph",
                    "cross",
                    "effects",
                    "fit",
                    "bias",
                    "extend",
                    "proof",
                    "entrytest",
                    "signal",
                    "curriculum",
                    *(k + "-receipts" for k in ACTORS),
                )
            ),
        ],
    )


if __name__ == "__main__":
    main()
