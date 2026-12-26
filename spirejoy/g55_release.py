"""Build the tested local package without touching the game."""

import json
from pathlib import Path

import g55_eval
from g54_release import archive
from g55_suite import ARMS
from v8_collect import digest

GUIDE = """# Scratch 55 · 离线试跑

Apple Silicon macOS。解压后在目录内运行，和游戏助手分开。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 151100000
uv run --no-project python play.py Silent 151100000 --model strict
uv run --no-project python play.py Silent 151100000 --model oplan --trace example.json
~~~

默认 full 使用三场战斗和下一位 Boss 的辅助目标与一回合战斗试算。joint 关闭试算。off 和 poff 分别为两种模式下的推理关图对照。strict 是从随机权重开始的纯终局两阶段，win 是同起点纯胜负。其余配置见 README 和 actors.json。complete_j 是规则分。预测头只在训练和诊断时使用。包内沿用已验证的 horizon54 模拟器。
"""
if __name__ == "__main__":
    if len(ARMS) != 14:
        raise ValueError("missing arms")
    offers = Path("results/graph55-offers.json")
    if json.loads(offers.read_text())["source"] != digest(g55_eval.file("full")):
        raise ValueError("foreign offers")
    archive(g55_eval, 55, GUIDE, [str(offers)])
