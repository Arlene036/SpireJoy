"""Ship offline actors after model, evaluator and graph integrity checks."""

import json
from pathlib import Path

import g57_eval
from g54_release import archive
from g56_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 57 · 双塔实验

适用于 Apple Silicon 的 macOS。解压后在解压目录中运行。脚本仅启动本地模拟器，不接入游戏。首次执行示例中的 --trace 时会新建文件，已有同名文件时请选择新名字。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 155100000 --model strict
uv run --no-project python play.py Ironclad 155100000 --model course
uv run --no-project python play.py Silent 155100000 --model pre
uv run --no-project python play.py Silent 155100000 --model win
uv run --no-project python play.py Silent 155100000 --model full --trace example.json
~~~

strict 使用纯爽感预训和通关加爽感微调。pre 停在第一阶段末。win 从相同的随机起点只按通关训练。第二阶段另有 course 加过战进度、distill 学习单回合试算、full 两者都加。full 是实验名称，不代表实测最优。off 关闭 full 抓牌图谱，raw 关闭 full 战斗试算。全部组合见 actors.json。complete_j 是含败局的规则分。实验模型未通过胜率或人工盲评验收。
"""


def main():
    report = json.loads(Path("results/graph57.json").read_text())
    ctx = Path("results/graph57-context.json")
    reader = Path("results/graph57-reader.json")
    replay = json.loads(reader.read_text())
    skips = Path("results/graph57-skip.json")
    stratified = json.loads(skips.read_text())
    cases = Path("results/graph57-case.json")
    review = json.loads(cases.read_text())
    obs = json.loads(ctx.read_text())
    check = Path("results/graph57-validate.json")
    if (
        replay["source"] != report["files"]["swapCombat"]
        or replay["replays"] != 2000
        or replay["code"] != digest(Path("g57_uid.py"))
        or stratified["source"] != report["files"]["course"]
        or stratified["panel"]
        != json.loads(Path("results/graph57-audit.json").read_text())["panel"]
        or any(x["source"] != report["files"][k] for k, x in review.items())
        or report["validation"] != digest(check)
        or obs["source"] != digest(Path("knowledge/graph.json"))
        or any(report["files"][k] != d for k, d in obs["files"].items())
    ):
        raise ValueError("post-test provenance mismatch")
    archive(
        g57_eval,
        57,
        GUIDE,
        [str(check), str(ctx), str(cases), str(skips), str(reader)],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
