"""Bundle only checked self-trained actors and verify extracted replays."""

import json
from pathlib import Path

import g97_eval
from g54_release import archive
from g92_mix import BIN
from g97_play import stamp
from v8_collect import digest

GUIDE = """# Scratch 97 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在当前目录运行，无需连接游戏。默认 full。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 237100000
uv run --no-project python play.py Silent 237100000 --model terminal
uv run --no-project python play.py Silent 237100000 --model practice
uv run --no-project python play.py Silent 237100000 --model full --trace example.json
~~~

binary 仅以胜负为终局回报。base 是爽感预训练结束的模型。practice 完成两阶段训练。
terminal 和 assist 分别用终局排序和带过幕辅助的排序接管地图与火堆。map 和 camp 只接管对应决策。
more 与 full 追加相同预算的联合微调。off 只在 full 的推理中关图谱，boost 把图谱系数乘四，full_net 关战斗搜索。
--trace 使用新文件名。complete_j 是规则代理。模型还没有达到实战验收要求。
"""


def check():
    root = Path("results")

    def load(tag=""):
        return json.loads((root / ("graph97" + tag + ".json")).read_text())

    r = load()
    if r["source"] != digest(Path("g97_report.py")) or any(
        digest(Path(k)) != v for k, v in r["analyses"].items()
    ):
        raise ValueError("changed report")
    for key in ("navigation", "camp", "audit", "choices"):
        if (
            digest(root / f"graph97-{key}.json")
            != r["picks" if key == "choices" else key]
        ):
            raise ValueError("changed evidence")
    if any(digest(Path(k)) != v for k, v in load("-audit")["dependencies"].items()):
        raise ValueError("different probe")
    for key in ("context", "camp", "followup"):
        d = load("-" + key)
        if d["source"] != digest(Path(f"g97_{key}.py")):
            raise ValueError(key)
    if load("-camp")["nav"] != r["navigation"]:
        raise ValueError("changed navigation evidence")
    ctx = load("-context")
    if ctx["panel"] != digest(root / "graph89-panel.json") or any(
        x != stamp(k) for k, x in ctx["actors"].items()
    ):
        raise ValueError("changed context probe")
    probe = load("-followup")
    for key, name in (
        ("reader", "g92_followup.py"),
        ("reader_examples", "g94_examples.py"),
        ("branch", "g90_recheck.py"),
    ):
        if probe[key] != digest(Path(name)):
            raise ValueError("different followup")
    for k, x in probe["actors"].items():
        if x["actor"] != stamp(k) or x["data"] != r["files"][k]:
            raise ValueError("followup drift")
    for k in ("practice", "more", "full"):
        row = load("-" + k + "-receipts")
        if (
            row["actor"] != stamp(k)
            or row["data"] != r["files"][k]
            or any(
                row[f] != digest(Path(name))
                for f, name in {
                    "panel": "results/graph15.json",
                    "source": "g97_cases.py",
                    "observer": "g95_cases.py",
                    "reader": "g94_cases.py",
                    "effects": "g88_chain.py",
                    "contrast": "g94_burst.py",
                    "tracker": "g91_receipts.py",
                }.items()
            )
        ):
            raise ValueError("receipt drift")
    return [
        root / f"graph97-{s}.json"
        for s in (
            "navigation",
            "camp",
            "context",
            "followup",
            "practice-receipts",
            "more-receipts",
            "full-receipts",
        )
    ]


if __name__ == "__main__":
    archive(
        g97_eval,
        97,
        GUIDE,
        extra=[*check(), *sorted(Path(".").glob("g97_*.py")), "test_graph97.py"],
        binary=BIN,
    )
