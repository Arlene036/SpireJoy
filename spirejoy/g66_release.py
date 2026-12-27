"""Package verified frozen actors for offline use only."""

import json
from pathlib import Path

import g66_eval
import g66_short as short
from g54_release import archive
from g64_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 66 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在目录内运行。游戏助手未改动。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 173100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 173100000 --model win
uv run --no-project python play.py Silent 173100000 --model deep
~~~

full 从随机参数开始，先只奖励爽感，随后加入整局通关奖励。win 只奖励通关。base 是第一阶段的主组。bare 从训练开始就关掉图谱。off 与 boost 用 full 参数，分别在推理时关闭图谱或把它放大四倍。deep 用 full 参数试算两个回合。aux 和 win65 复用同起点训练的旧抓牌辅助损失作为对照。

另有三组 32 批的短实验。timing 先只奖励爽感再加入通关奖励，joint 从一开始就同时奖励两者，binary 只奖励通关。三组从第一批就提供一半模拟续局，以比较推迟通关奖励的影响。

--trace 可选，需要一个新文件名。complete_j 是整局战斗规则分，无法替代真人评价。详情见 GRAPH66.md。
"""


def main():
    report = json.loads(Path("results/graph66.json").read_text())
    files = {
        k: Path("results/graph66-" + k + ".json")
        for k in (
            "validate",
            "credit",
            "timing",
            "followup",
            "case",
            "context",
            "execution",
            "search",
            "wins",
            "picks",
            "bank",
            "curriculum",
            "panel",
            "graph",
        )
    }
    checks = {k: json.loads(p.read_text()) for k, p in files.items()}
    for k in ("validation", "curriculum", "panel"):
        if report[k] != digest(files["validate" if k == "validation" else k]):
            raise ValueError("stale comparison")
    w = json.loads(Path("results/graph66-audit.json").read_text())["weights"]
    credit = checks["credit"]
    if (
        report["source"] != digest(Path("g66_report.py"))
        or report["files"] != checks["wins"]["files"]
        or checks["picks"]["panel"] != digest(Path("results/graph15.json"))
        or checks["graph"]["panel"] != report["panel"]
        or checks["context"]["source"] != digest(Path("knowledge/graph.json"))
        or checks["search"]["execution"] != digest(files["execution"])
        or checks["curriculum"]["bank"] != digest(files["bank"])
        or any(
            report["files"][k] != v
            for tag in ("picks", "context", "execution")
            for k, v in checks[tag]["files"].items()
        )
        or any(report["files"][k] != v["source"] for k, v in checks["case"].items())
        or any(w[k] != v for k, v in checks["graph"]["weights"].items())
        or any(w[k] != v["model"] for k, v in checks["followup"]["arms"].items())
        or any(
            w["full"] != v["model"] for v in checks["followup"]["held_full"].values()
        )
        or credit["64"]["verified"] != w["base"]
        or credit["16"]["verified"] != w["early"]
        or credit["exports"]
        != [
            json.loads(x)["source"]["build"]
            for x in (g66_eval.BASE / "full/train.jsonl").read_text().splitlines()[:64]
        ]
    ):
        raise ValueError("unmatched evidence")
    snapshots = {}
    for k in short.KEYS:
        if (
            short.meta(k) != checks["timing"]["meta"][k]
            or digest(short.file(k)) != checks["timing"]["files"][k]
        ):
            raise ValueError("wrong reward schedule")
        c, e = short.configure(k, "Silent", g66_eval.TEST[0])
        snapshots[k] = (c, e, short.read(k))
    archive(
        g66_eval,
        66,
        GUIDE,
        [
            *map(str, files.values()),
            "GRAPH66.md",
            "GRAPH66_EXTRA.md",
            "GRAPH66_TIMING.md",
        ],
        binary=BIN,
        checkpoints=snapshots,
    )


if __name__ == "__main__":
    main()
