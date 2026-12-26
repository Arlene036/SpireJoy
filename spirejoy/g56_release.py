"""Reproducible macOS test bundle. No interaction with the installed game."""

from g54_release import archive
from g56_cross import study, verify
from g56_mix import BIN

GUIDE = """# Scratch 56 · 离线实验

适用于 Apple Silicon 的 macOS。解压后在目录内运行。脚本只启动本地模拟器，不连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 153100000 --model full
uv run --no-project python play.py Ironclad 153100000 --model win
uv run --no-project python play.py Silent 153100000 --model pre
uv run --no-project python play.py Silent 153100000 --model off
uv run --no-project python play.py Silent 153100000 --model raw --trace example.json
~~~

full 是随机初始化的两阶段策略，战斗时使用两回合试算。pre 停在第一阶段末。win 仅以通关训练，和 full 使用相同的图谱和试算。off 只关闭推理图谱。raw 保留图谱并关闭战斗试算。both 是额外的自训对照，训练预算与主实验不同。其余组合见 README.md。complete_j 是规则打分。--trace 可选，写入新文件。每次指定相同模型、角色和开局可重现同一条轨迹。
"""

if __name__ == "__main__":
    verify()
    import json
    from pathlib import Path

    from v8_collect import digest

    report = json.loads(Path("results/graph56.json").read_text())
    for label, stem in (
        ("validation", "validate"),
        ("credit", "credit"),
        ("pilot", "pilot"),
    ):
        if digest(Path("results/graph56-" + stem + ".json")) != report[label]:
            raise ValueError("supplement changed")
    case = Path("results/graph56-case.json")
    if json.loads(case.read_text())["source"] != report["files"]["full"]:
        raise ValueError("case mismatch")
    archive(
        study,
        56,
        GUIDE,
        [
            "results/graph56-pilot.json",
            "results/graph56-credit.json",
            "results/graph56-validate.json",
            "results/graph56-case.json",
        ],
        binary=BIN,
    )
