"""Package the offline scratch models and check against the paired run manifests."""

import json
from pathlib import Path

import g68_eval
from g54_release import archive
from g68_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 68 · 本地离线试跑

Apple Silicon macOS，解压后在终端进入此目录。运行不会连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 177100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 177100000 --model wide
uv run --no-project python play.py Silent 177100000 --model win
~~~

full 先学爽感，再把通关加入奖励。wide 从完全相同的预训练点开始微调，用相同回合预算只看本回合。flat 仅让 full 推理时改用 wide 试算，deep 仅让 wide 推理时改用 full 试算。base 只完成预训练，win 全程只奖励通关。bare 全程关闭图谱。off 和 boost 只对 full 在推理时撤去图谱或放大四倍。

--trace 用于导出对局记录，请选新文件名。complete_j 是整局规则分。详情见 GRAPH68.md。
"""


def main():
    report = json.loads(Path("results/graph68.json").read_text())
    files = {
        k: Path(f"results/graph68-{k}.json")
        for k in (
            "validate",
            "picks",
            "case",
            "context",
            "panel",
            "wins",
            "followup",
            "pilot",
            "frontier",
            "graph",
            "transfer",
            "build",
            "support",
            "temp",
            "split",
        )
    }
    docs = {k: json.loads(p.read_text()) for k, p in files.items()}
    for k in ("validate", "panel", "pilot", "followup", "frontier"):
        if digest(files[k]) != report["validation" if k == "validate" else k]:
            raise ValueError("unmatched " + k)
    for k in ("picks", "wins"):
        if docs[k]["files"] != report["files"]:
            raise ValueError("different runs")
    for k, record in docs["followup"]["arms"].items():
        if record["model"] != report["locks"][k]["source"]:
            raise ValueError("mismatched combat actor")
    for k, control in docs["panel"]["source"]["actors"].items():
        if control != report["locks"][k]:
            raise ValueError("different panel actor")
    if docs["frontier"]["manifest"]["actor"] != report["locks"]["base"]:
        raise ValueError("different frontier actor")
    for k in ("base", "full"):
        if docs["transfer"]["source"]["actors"][k] != report["locks"][k]:
            raise ValueError("wrong transfer model")
        if docs["graph"]["models"][k] != report["locks"][k]["source"]:
            raise ValueError("wrong graph model")
    if (
        docs["graph"]["panel"]
        != json.loads(Path("results/graph68-audit.json").read_text())["panel"]
    ):
        raise ValueError("wrong graph panel")
    if (
        docs["build"]["actors"] != docs["transfer"]["source"]["actors"]
        or docs["build"]["reference"] != docs["transfer"]["base-full"]
    ):
        raise ValueError("inconsistent build ablation")
    support = docs["support"]
    temp = docs["temp"]["source"]
    if (
        support["input"] != report["files"]["full"]
        or temp["input"] != support["input"]
        or temp["full"] != report["locks"]["full"]
        or temp["graph"] != support["graph"]
        or temp["support"] != support["source"]
        or any(
            docs["temp"]["results"][hero]["1.0"]["support"] != values["summary"]
            for hero, values in support["heroes"].items()
        )
    ):
        raise ValueError("different post-test menus")
    split = docs["split"]["source"]
    if (
        split["input"] != temp["input"]
        or split["full"] != temp["full"]
        or split["cold"] != docs["temp"]["files"]["0.35"]
    ):
        raise ValueError("wrong temperature factorial")
    archive(
        g68_eval,
        68,
        GUIDE,
        [*map(str, files.values()), "GRAPH68.md"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
