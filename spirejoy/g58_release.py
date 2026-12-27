"""Ship offline actors after model, evaluator and graph integrity checks."""

import json
from pathlib import Path

import g58_eval
from g54_release import archive
from g56_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 58 · 双塔实验

适用于 Apple Silicon 的 macOS。解压后在解压目录中运行。脚本仅启动本地模拟器，不接入游戏。首次执行示例中的 --trace 时会新建文件，已有同名文件时请选择新名字。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 157100000 --model strict
uv run --no-project python play.py Ironclad 157100000 --model course
uv run --no-project python play.py Silent 157100000 --model pre
uv run --no-project python play.py Silent 157100000 --model win
uv run --no-project python play.py Silent 157100000 --model full --trace example.json
~~~

strict 使用纯爽感预训和通关加爽感微调。pre 停在第一阶段末。win 从相同的随机起点只按通关训练。course 加通关进度，private 再加入独立战斗层蒸馏，shared 允许蒸馏影响共享层。rank 在 course 上拟合抓牌分叉，full 在 private 上拟合抓牌分叉，flat 用等概率目标替换 full 的分叉目标。full 是实验名称，不代表实测最优。off 关闭 full 抓牌图谱，raw 关闭 full 战斗试算。全部组合见 actors.json。complete_j 是含败局的规则分。实验模型未通过胜率或人工盲评验收。
"""


def main():
    report = json.loads(Path("results/graph58.json").read_text())
    ctx = Path("results/graph58-context.json")
    skips = Path("results/graph58-skip.json")
    stratified = json.loads(skips.read_text())
    cases = Path("results/graph58-case.json")
    review = json.loads(cases.read_text())
    obs = json.loads(ctx.read_text())
    check = Path("results/graph58-validate.json")
    routes = Path("results/graph58-routes.json")
    localized = json.loads(routes.read_text())
    if (
        localized["source"] != report["files"]["private"]
        or localized["code"] != digest(Path("g58_routes.py"))
        or any(lock != report["locks"][k] for k, lock in localized["locks"].items())
    ):
        raise ValueError("wrong route controls")
    split = Path("results/graph58-split.json")
    mix = json.loads(split.read_text())
    attr = Path("results/graph58-attribute.json")
    parts = json.loads(attr.read_text())
    if (
        mix["code"] != digest(Path("g58_split.py"))
        or parts["code"] != digest(Path("g58_attribute.py"))
        or any(d != report["files"][k] for k, d in mix["files"].items())
        or any(lock != report["locks"][k] for k, lock in mix["locks"].items())
        or parts["panel"] != stratified["panel"]
        or any(
            d
            != report["training"][report["locks"][k]["actor"]["arm"]]["tensors"]["128"]
            for k, d in parts["models"].items()
        )
    ):
        raise ValueError("unexpected diagnostic inputs")
    if (
        any(report["files"][k] != d for k, d in stratified["files"].items())
        or stratified["panel"]
        != json.loads(Path("results/graph58-audit.json").read_text())["panel"]
        or any(x["source"] != report["files"][k] for k, x in review.items())
        or report["validation"] != digest(check)
        or obs["source"] != digest(Path("knowledge/graph.json"))
        or any(report["files"][k] != d for k, d in obs["files"].items())
    ):
        raise ValueError("post-test provenance mismatch")
    archive(
        g58_eval,
        58,
        GUIDE,
        [
            str(check),
            str(ctx),
            str(cases),
            str(skips),
            str(split),
            str(attr),
            str(routes),
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
