"""Bundle only checked self-trained actors and verify extracted replays."""

import json
from pathlib import Path

import g99_eval
from g54_release import archive
from g98_play import BIN
from g99_play import stamp
from v8_collect import digest

GUIDE = """# Scratch 99 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在当前目录运行。默认 full。无需连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 241100000
uv run --no-project python play.py Silent 241100000 --model binary
uv run --no-project python play.py Silent 241100000 --model teach
uv run --no-project python play.py Silent 241100000 --model full --trace example.json
~~~

win64、joy64 对应随机起点的纯胜负、纯爽感预训练。binary、practice 训练至 128 批。
fixed 使用 24 批联合追加更新。teach 将战斗蒸馏目标温度改为 0.30。
flat、full 在 teach 基础上分别学习等概率目标和所有合法抓牌选项的模拟回报。
off 和 boost 改变 full 的推理图谱强度。cold、teach_cold、chill、binary_cold 分别降低 fixed、teach、full、binary 的战斗采样温度。
以 _net 结尾的配置移除战斗搜索。每种配置对应的权重和推理设置见 actors.json。
complete_j 是规则代理分。可用 --trace 保留本次模拟的完整记录。无实战部署。
"""


def check():
    root = Path("results")

    def load(tag=""):
        return json.loads((root / ("graph99" + tag + ".json")).read_text())

    r = load()
    if r["source"] != digest(Path("g99_report.py")) or any(
        digest(Path(k)) != v for k, v in r["analyses"].items()
    ):
        raise ValueError("changed report")
    for tag, key in (
        ("probes", "probes"),
        ("audit", "audit"),
        ("choices", "picks"),
        ("pilot", "pilot"),
    ):
        if digest(root / f"graph99-{tag}.json") != r[key]:
            raise ValueError("changed analysis")
    for tag in ("probes", "audit"):
        info = load("-" + tag)
        if info["source"] != digest(Path(f"g99_{tag}.py")) or any(
            digest(Path(k)) != v for k, v in info["dependencies"].items()
        ):
            raise ValueError("changed computation")
    if digest(root / "graph97-navigation.json") != r["navigation"]:
        raise ValueError("changed navigation")
    evidence = load("-probes")
    if any(stamp(k) != v for k, v in evidence["actors"].items()) or evidence[
        "late_index"
    ] != digest(Path("runs/g99/late.jsonl")):
        raise ValueError("changed fork evidence")
    if load("-pilot")["source"] != digest(Path("g99_pilot.py")):
        raise ValueError("changed pilot")
    probe = load("-followup")
    if probe["source"] != digest(Path("g99_followup.py")):
        raise ValueError("changed checks")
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
    for k in ("fixed", "flat", "full"):
        row = load("-" + k + "-receipts")
        if (
            row["actor"] != stamp(k)
            or row["data"] != r["files"][k]
            or any(
                row[f] != digest(Path(name))
                for f, name in {
                    "panel": "results/graph15.json",
                    "source": "g99_cases.py",
                    "observer": "g95_cases.py",
                    "reader": "g94_cases.py",
                    "effects": "g88_chain.py",
                    "contrast": "g94_burst.py",
                    "tracker": "g91_receipts.py",
                }.items()
            )
        ):
            raise ValueError("receipt drift")
    return [root / "graph97-navigation.json"] + [
        root / f"graph99-{s}.json"
        for s in (
            "probes",
            "pilot",
            "followup",
            "fixed-receipts",
            "flat-receipts",
            "full-receipts",
        )
    ]


if __name__ == "__main__":
    archive(
        g99_eval,
        99,
        GUIDE,
        extra=[*check(), *sorted(Path(".").glob("g99_*.py")), "test_graph99.py"],
        binary=BIN,
    )
