"""Bundle only checked self-trained actors and verify extracted replays."""

import json
from pathlib import Path

import g98_report
from g54_release import archive
from g98_play import BIN, stamp
from v8_collect import digest

GUIDE = """# Scratch 98 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在当前目录运行，无需连接游戏。默认 full。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 239100000
uv run --no-project python play.py Silent 239100000 --model terminal
uv run --no-project python play.py Silent 239100000 --model practice
uv run --no-project python play.py Silent 239100000 --model full --trace example.json
~~~

start 是随机初始网络，joy64 和 win64 是两个第 64 批的检查点。三者也启用图谱和战斗搜索。
binary 用纯胜负终局回报。practice 从随机初始化开始，两阶段训练到第 128 批。bridge 是上轮联合训练组。
terminal 追加 24 批训练，地图与火堆由终局排序接管。fixed 修复同名牌计数。early 和 full 在修复基础上分别练习第一幕和第二幕。
patched 和 revert 分别只在推理时给 terminal 打开修复和给 fixed 关闭修复。
off 给 full 关闭图谱，boost 将图谱偏置乘四。full_net 和 fixed_net 关闭各自的战斗搜索。
--trace 使用新文件名。complete_j 是规则代理。模型还没有达到实战验收要求。
"""


def check():
    root = Path("results")

    def load(tag=""):
        return json.loads((root / ("graph98" + tag + ".json")).read_text())

    r = load()
    if r["source"] != digest(Path("g98_report.py")) or any(
        digest(Path(k)) != v for k, v in r["analyses"].items()
    ):
        raise ValueError("changed report")
    for key in ("fights", "audit", "choices"):
        if (
            digest(root / f"graph98-{key}.json")
            != r["picks" if key == "choices" else key]
        ):
            raise ValueError("changed evidence")
    if any(digest(Path(k)) != v for k, v in load("-audit")["dependencies"].items()):
        raise ValueError("different probe")
    for key in ("context", "fights", "followup"):
        d = load("-" + key)
        if d["source"] != digest(Path(f"g98_{key}.py")):
            raise ValueError(key)
    if digest(root / "graph97-navigation.json") != r["navigation"]:
        raise ValueError("changed navigation evidence")
    skip = load("-skip")
    if (
        skip["source"] != digest(Path("g98_skip.py"))
        or any(
            v["log"] != r["training"]["practice" if k == "joy64" else k]["log"]
            for k, v in skip["runs"].items()
            if k in ("fixed", "full", "early")
        )
        or any(
            skip["runs"][k]["log"] != r["lineage"]["practice"]["log"]
            for k in ("joy64", "practice")
        )
    ):
        raise ValueError("changed skip audit")
    fights = load("-fights")
    if any(v != stamp(k) for k, v in fights["actors"].items()) or fights[
        "index"
    ] != digest(Path("runs/g98/positions.jsonl")):
        raise ValueError("stale fight panel")
    ctx = load("-context")
    if ctx["swap"] != digest(Path("g97_context.py")) or ctx["audit"] != digest(
        Path("g98_audit.py")
    ):
        raise ValueError("changed input intervention")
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
    for k in ("practice", "terminal", "fixed", "early", "full"):
        row = load("-" + k + "-receipts")
        if (
            row["actor"] != stamp(k)
            or row["data"] != r["files"][k]
            or any(
                row[f] != digest(Path(name))
                for f, name in {
                    "panel": "results/graph15.json",
                    "source": "g98_cases.py",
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
        root / f"graph98-{s}.json"
        for s in (
            "fights",
            "skip",
            "context",
            "followup",
            "practice-receipts",
            "terminal-receipts",
            "fixed-receipts",
            "early-receipts",
            "full-receipts",
        )
    ]


if __name__ == "__main__":
    archive(
        g98_report,
        98,
        GUIDE,
        extra=[*check(), *sorted(Path(".").glob("g98_*.py")), "test_graph98.py"],
        binary=BIN,
    )
