"""Pack sampled and deterministic actors, verifying replay and provenance."""

import json
from pathlib import Path

import g59_eval
from g54_release import archive
from g56_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 59 · 离线复跑

适用于 Apple Silicon 的 macOS。解压后在目录中运行，不连接游戏。默认 full 为单独更新抓牌读出层的实验组。其他组合见 actors.json。--trace 会新建文件，保留本地战斗记录和抓牌。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 159100000 --model strict
uv run --no-project python play.py Silent 159100000 --model win
uv run --no-project python play.py Silent 159100000 --model course
uv run --no-project python play.py Ironclad 159100000 --model sustain
uv run --no-project python play.py Silent 159100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 159100000 --model greedy
~~~

win 只按通关训练。strict 先用爽感，后用爽感和通关。course 增加过战与过幕进度。sustain 在最后 64 批调低短局的爽感权重并延长进度计分。greedy 为 course 在所有菜单选最高分。base 为追加训练之前的进度策略。full 从 base 单独拟合抓牌，off 在 full 上关闭图谱，delay 在 full 上增加试算回合。complete_j 为终局规则代理。"""


def main():
    summary = json.loads(Path("results/graph59.json").read_text())
    files = {
        k: Path(f"results/graph59-{k}.json")
        for k in ("validate", "case", "context", "pilot", "rank")
    }
    ctx = json.loads(files["context"].read_text())
    cases = json.loads(files["case"].read_text())
    if (
        digest(files["validate"]) != summary["validation"]
        or json.loads(files["rank"].read_text())["panel"]
        != json.loads(Path("results/graph59-audit.json").read_text())["panel"]
        or ctx["source"] != digest(Path("knowledge/graph.json"))
        or any(summary["files"][k] != d for k, d in ctx["files"].items())
        or any(summary["files"][k] != v["source"] for k, v in cases.items())
    ):
        raise ValueError("changed controls")
    archive(
        g59_eval,
        59,
        GUIDE,
        [*map(str, files.values()), "joyrm/sustained59.py"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
