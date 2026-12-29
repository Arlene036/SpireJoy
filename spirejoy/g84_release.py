"""Pack checkpoints and the evidence used by the report into a local offline demo."""

import json
from pathlib import Path

import g84_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 84 · 离线研究包

适用于 Apple Silicon macOS。解压后在终端进入该目录运行，不连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 210100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 210100000 --model strict
uv run --no-project python play.py Silent 210100000 --model off
~~~

full 是本轮两阶段模型，strict 关闭新增的抓牌学习项，win 只用胜负。
off 与 control 分别关闭 full 与 strict 的推理图谱，bare 从训练起关闭图谱。
boost 将 full 的推理图谱乘以 4。cold 和 sharpen 只把各自战斗温度降到 0.3。
base 是 full 的第一阶段。complete_j 是规则分。请给 --trace 指定新文件。
"""


def main():
    paths = {
        f.stem.removeprefix("graph84-"): f
        for f in Path("results").glob("graph84-*.json")
    }
    docs = {k: json.loads(f.read_text()) for k, f in paths.items()}
    main = json.loads(Path("results/graph84.json").read_text())
    for k in ("rank", "audit", "transfer"):
        if docs[k]["panel"] != digest(paths["panel"]):
            raise ValueError("panel changed")
    for actor, prefix in (("full", ""), ("strict", "strict-")):
        for key, field in [
            (prefix + "settlement", "data"),
            (prefix + "cases", "source"),
            (actor + "-hold", "data"),
        ]:
            if docs[key][field] != main["files"][actor]:
                raise ValueError("record mismatch")
    for k, src in (
        ("audit", "gate"),
        ("camp", "camp"),
        ("rank", "rank"),
        ("transfer", "transfer"),
        ("diverge", "diverge"),
        ("full-hold", "hold"),
        ("strict-hold", "hold"),
        ("cases", "cases"),
        ("strict-cases", "cases"),
        ("settlement", "settlement"),
        ("strict-settlement", "settlement"),
    ):
        if docs[k]["code"] != digest(Path(f"g84_{src}.py")):
            raise ValueError("analysis changed")
    if (
        docs["panel"]["source"]["code"] != digest(Path("g84_panel.py"))
        or docs["picks"]["files"] != main["files"]
        or docs["wins"]["files"] != main["files"]
        or docs["camp"]["actor"] != main["locks"]["strict"]
        or main["transfer"] != digest(paths["transfer"])
    ):
        raise ValueError("different matched cohort")
    extra = [
        str(p)
        for k, p in sorted(paths.items())
        if k not in {"audit", "usage", "choices"}
    ]
    archive(
        g84_eval,
        84,
        GUIDE,
        [*extra, "GRAPH84.md", "g84_policy.py", "g84_train.py"],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
