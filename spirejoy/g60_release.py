"""Pack sampled and deterministic actors, verifying replay and provenance."""

import json
from pathlib import Path

import g60_eval
from g26_eval import HEROES
from g54_release import archive
from g60_boost import CONFIG
from g60_mix import BIN
from g60_policy import BASE
from v8_collect import digest

GUIDE = """# Scratch 60 · 离线复跑

适用于 Apple Silicon 的 macOS。解压后在目录中运行，不连接游戏。默认 full 为联合训练后按单位温度采样。--trace 会新建文件，保留本地战斗记录和抓牌。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 161100000 --model win
uv run --no-project python play.py Silent 161100000 --model course
uv run --no-project python play.py Ironclad 161100000 --model local
uv run --no-project python play.py Silent 161100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 161100000 --model mixed
uv run --no-project python play.py Silent 161100000 --model greedy
~~~

win 全程只按通关训练。base 是追加前的进度组。course 延续原进度训练。local 增加当战胜负优势。temp 分开三类动作的采样温度。full 同时使用两项改动。off 在 full 上关图谱。mixed 和 greedy 分别以训练温度和最高分运行 full。boost 在 full 的同一份权重上将图谱分乘四。其他组合见 actors.json。complete_j 为规则代理。"""


def main():
    summary = json.loads(Path("results/graph60.json").read_text())
    files = {
        k: Path(f"results/graph60-{k}.json")
        for k in (
            "validate",
            "case",
            "context",
            "pilot",
            "rank",
            "stages",
            "boost",
            "signal",
            "wins",
            "boost-usage",
        )
    }
    ctx = json.loads(files["context"].read_text())
    cases = json.loads(files["case"].read_text())
    b = json.loads(files["boost"].read_text())
    wins = json.loads(files["wins"].read_text())
    if wins["files"] != {**summary["files"], "boost": b["records"]}:
        raise ValueError("unverified wins")
    records = BASE / "boost-results.jsonl"
    signal = json.loads(files["signal"].read_text())
    if (
        b["file"] != summary["files"]["full"]
        or b["source"] != summary["locks"]["full"]
        or b["coefficients"] != json.loads(CONFIG.read_text())["coefficients"]
        or b["records"] != digest(records)
        or any(summary["locks"][k] != s for k, s in signal["actors"].items())
        or signal["panel"] != json.loads(files["rank"].read_text())["panel"]
    ):
        raise ValueError("wrong graph comparison")
    stages = json.loads(files["stages"].read_text())
    if (
        any(summary["files"][k] != stages["files"][k] for k in ("win", "base"))
        or digest(files["validate"]) != summary["validation"]
        or json.loads(files["rank"].read_text())["panel"]
        != json.loads(Path("results/graph60-audit.json").read_text())["panel"]
        or ctx["source"] != digest(Path("knowledge/graph.json"))
        or any(summary["files"][k] != d for k, d in ctx["files"].items())
        or any(summary["files"][k] != v["source"] for k, v in cases.items())
    ):
        raise ValueError("changed controls")
    runs = list(map(json.loads, records.read_text().splitlines()))
    reference = {
        h: max(runs[i::2], key=lambda x: x["won"]) for i, h in enumerate(HEROES)
    }
    archive(
        g60_eval,
        60,
        GUIDE,
        [*map(str, files.values()), "joyrm/combat60.py"],
        binary=BIN,
        graph_variants=[("boost", "full", CONFIG, reference)],
    )


if __name__ == "__main__":
    main()
