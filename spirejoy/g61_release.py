"""Package self-trained A10 checkpoints after independent result and replay checks."""

import json
from pathlib import Path

import g61_eval
from g54_release import archive
from g60_mix import BIN
from g61_policy import TEST
from g61_stages import FOLDERS, load, settings
from v8_collect import digest

GUIDE = """# Scratch 61 · 离线复跑

适用于 Apple Silicon 的 macOS。解压后在目录内运行。默认 full 是加入分叉价值回归的实验组。--trace 可保存抓牌与战斗记录，文件名需未被占用。这里的 complete_j 是规则评分。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 163100000 --model pre
uv run --no-project python play.py Ironclad 163100000 --model strict
uv run --no-project python play.py Silent 163100000 --model win
uv run --no-project python play.py Silent 163100000 --model full --trace example.json
uv run --no-project python play.py Silent 163100000 --model greedy
~~~

win 全程只用胜负。pre 只用爽感。strict192 和 strict 为严格两阶段的中间及最后检查点。base 是含进度、当战胜负与分温训练的父模型。ppo、flat、full 从 base 分别继续普通 PPO、额外回归收窄的分差、额外回归收窄且由分叉价值修正的分差。off 和 boost 分别在 full 上关闭和放大图谱分。greedy 是 full 的最高分模式，其他最高分组合见 actors.json。包内模型不接入游戏。"""


def main():
    summary = json.loads(Path("results/graph61.json").read_text())
    files = {
        k: Path(f"results/graph61-{k}.json")
        for k in (
            "validate",
            "case",
            "context",
            "wins",
            "critic",
            "transfer",
            "stages",
            "ablation",
            "history",
            "exposure",
            "execution",
        )
    }
    obj = {k: json.loads(p.read_text()) for k, p in files.items()}
    ctx = obj["context"]
    stages = obj["stages"]
    if (
        obj["wins"]["files"] != summary["files"]
        or digest(files["validate"]) != summary["validation"]
        or digest(files["critic"]) != summary["critic"]
        or any(
            obj["transfer"][k] != obj["critic"][v]
            for k, v in (("targets", "targets"), ("panel", "hold"))
        )
        or digest(Path("g61_execution.py")) != obj["execution"]["source"]
        or any(
            digest(g61_eval.file(k)) != d for k, d in obj["execution"]["files"].items()
        )
        or digest(Path("g61_exposure.py")) != obj["exposure"]["code"]
        or digest(Path("g61_ablation.py")) != obj["ablation"]["source"]
        or any(obj["ablation"][k] != obj["critic"][k] for k in ("fit", "hold"))
        or digest(Path("g61_history.py")) != obj["history"]["code"]
        or any(summary["locks"][k] != v for k, v in obj["history"]["locks"].items())
        or digest(Path("g61_transfer.py")) != obj["transfer"]["code"]
        or any(
            summary["training"]["value" if k == "full" else k]["tensors"]["264"] != v
            for k, v in obj["transfer"]["weights"].items()
        )
        or ctx["source"] != digest(Path("knowledge/graph.json"))
        or any(summary["files"][k] != d for k, d in ctx["files"].items())
        or any(summary["files"][k] != v["source"] for k, v in obj["case"].items())
        or any(digest(g61_eval.file(k)) != d for k, d in stages["files"].items())
        or digest(Path("g61_stages.py")) != stages["script"]
        or digest(FOLDERS["strict"] / "scratch.pt")
        != stages["training"]["tensors"]["264"]
    ):
        raise ValueError("changed results")
    extra = {k: (*settings(k, "Silent", TEST[0]), load(k)) for k in FOLDERS}
    archive(
        g61_eval,
        61,
        GUIDE,
        [*map(str, files.values()), "joyrm/combat60.py"],
        binary=BIN,
        checkpoints=extra,
    )


if __name__ == "__main__":
    main()
