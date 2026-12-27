"""Ship only continuous inference and verified research results."""

import json
from pathlib import Path

import g62_eval
from g54_release import archive
from g60_mix import BIN
from g62_policy import BASE
from v8_collect import digest

GUIDE = """# Scratch 62 · 离线复跑

适用于 Apple Silicon 的 macOS，解压后在目录内运行。所有配置从第一层出发。full 是严格两阶段加后期训练局面，open 以同样的训练种子从第一层继续学，joy 在本轮仅用爽感。base 是追加前的两阶段模型。pure 全程仅用通关奖励，win 也仅用通关奖励并共享后期局面。off 和 boost 关闭或放大 full 的图谱。greedy 选择 full 最高分动作。其他配置在 actors.json。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 165100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 165100000 --model open
uv run --no-project python play.py Silent 165100000 --model pure
~~~

--trace 可选，文件名需未被占用。complete_j 是规则代理。不要把训练期的续打结果当成从第一层出发的通关率。包内模型不接入游戏。
"""


def main():
    main = json.loads(Path("results/graph62.json").read_text())
    files = {
        k: Path(f"results/graph62-{k}.json")
        for k in (
            "validate",
            "case",
            "context",
            "wins",
            "transfer",
            "reset",
            "first",
            "gradient",
            "credit",
            "followup",
            "search",
            "execution",
            "example",
            "path",
        )
    }
    r = {k: json.loads(v.read_text()) for k, v in files.items()}
    if (
        main["files"] != r["wins"]["files"]
        or any(
            digest(files[k]) != main[label]
            for k, label in (
                ("transfer", "transfer"),
                ("reset", "reset"),
                ("validate", "validation"),
            )
        )
        or r["context"]["source"] != digest(Path("knowledge/graph.json"))
        or any(main["files"][k] != v["source"] for k, v in r["case"].items())
        or any(
            main["files"][k] != d
            for t in ("context", "execution")
            for k, d in r[t]["files"].items()
        )
        or any(
            r[k]["source"] != digest(Path(f"g62_{k}.py"))
            for k in ("first", "gradient", "reset", "execution", "example", "wins")
        )
        or r["path"]["source"] != digest(Path("g62_path.py"))
        or r["path"]["first"] != digest(files["first"])
        or r["example"]["reference"] != digest(files["first"])
        or r["followup"]["source"] != digest(Path("g62_followup.py"))
        or r["followup"]["reference"] != digest(Path("results/graph62-choices.json"))
        or r["search"]["source"] != digest(Path("g62_search.py"))
        or r["search"]["execution"] != digest(files["execution"])
        or r["credit"]["source"] != digest(Path("g62_credit.py"))
        or r["credit"]["training"] != digest(BASE / "full/training.json")
        or len(r["credit"]["records"]) != 32
        or any(
            r["credit"]["records"][x["batch"] - 1]["active"] != x["active"]["W"]
            for x in r["gradient"]["batches"]
        )
        or r["gradient"]["schedule"] != r["reset"]["schedule"]
        or any(
            x["checkpoint"] != main["training"]["full"]["tensors"][str(x["batch"] - 1)]
            for x in r["gradient"]["batches"]
        )
        or r["first"]["model"]
        != json.loads(
            (BASE / "open/train.jsonl")
            .read_text()
            .splitlines()[r["first"]["batch"] - 1]
        )["source"]
        or main["source"] != digest(Path("g62_report.py"))
    ):
        raise ValueError("mismatched sources or replays")
    archive(g62_eval, 62, GUIDE, [*map(str, files.values()), "GRAPH62.md"], binary=BIN)


if __name__ == "__main__":
    main()
