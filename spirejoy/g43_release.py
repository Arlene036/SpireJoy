"""Assemble the Apple Silicon experiment kit and replay every exported actor."""

import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g26_eval import HEROES, identity
from g39_build import BIN
from g43_eval import OUT, POLICIES, read
from v8_collect import digest

QUICKSTART = """# Scratch 43 · 离线运行

适用于 Apple Silicon 的 macOS。解压后在此目录运行，默认使用严格两阶段 PPO 对照模型。示例使用 uv 和 Python 3.11 或更高版本，不需要游戏正在运行。

~~~sh
chmod +x scratch39
uv run --no-project python play.py Ironclad 133303000
uv run --no-project python play.py Silent 133701189 --model combine43 --trace case.json
uv run --no-project python play.py Silent 133303000 --model strict43 --no-graph
~~~

选项 `--model` 支持以下八个检查点。

| 标识 | 用途 |
| --- | --- |
| random43 | 从零纯胜负 |
| joy43 | 第一阶段仅爽感 |
| strict43 | 第二阶段爽感加完整通关 |
| parent43 | 联合练习起点 |
| victory43 | 仅胜负续训 |
| practice43 | 联合练习对照 |
| combine43 | 联合练习加排序 |
| rank43 | 严格第二阶段加排序 |

输出中的 `complete_j` 是全战斗窗口的规则分，`joy` 是短窗口对照，`won` 是整局通关位。`training_return` 仅列主轨迹回报，不含排序或额外练习的损失。默认温度为 1。使用 `--trace 新文件.json` 可另存模拟器事件。

[实验报告](README.md)提供成绩和局限。所有权重均从随机初始化的自博弈实验产生，存放在 `weights/`。运行包不修改游戏或助手。
"""


def archive():
    final = OUT / "Scratch43.zip"
    dest = final.with_suffix(".partial")
    policies = POLICIES
    locks = json.loads(Path("results/graph43.json").read_text())["locks"]
    if any(digest(BIN) != v["runner"] for v in locks.values()):
        raise ValueError("different simulator")
    baselines = {k: read(k) for k in POLICIES}
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..") / f, f)
        for path in Path("results").glob("graph43*.json"):
            z.write(path)
        for doc in (
            "GRAPH43_PLAN.md",
            "joyrm/finish39.py",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        z.writestr("START.md", QUICKSTART)
        z.write(BIN, "scratch39")
        z.write("g43_demo.py", "play.py")
        z.writestr("joyrm/__init__.py", "")
        src = Path("v9_score.py").read_text()
        z.writestr(
            "v9_score.py",
            "from collections import Counter,defaultdict,deque\n\n"
            + src[src.index("class Lots:") : src.index("def fights(")],
        )
        for name, path in policies.items():
            if identity(path) != locks[name]["model"]:
                raise ValueError("incompatible readout")
            for f in ("edges.json", "off.json", "combat.e2ew", "build.e2ew"):
                z.write(path / f, name + "/" + f)
        for name, folder in policies.items():
            z.write(folder / "scratch.pt", "weights/" + name + ".pt")
        base = (
            "https://github.com/Arlene036/SpireJoy/blob/codex/spire-toy-rlhf/spirejoy/"
        )

        def relink(m):
            s = m.group(1)
            if s.startswith("../"):
                return "](" + base.removesuffix("spirejoy/") + s[3:] + ")"
            return (
                "]("
                + (s if s.startswith(("http", "#")) or s in z.namelist() else base + s)
                + ")"
            )

        z.writestr(
            "README.md",
            "[离线运行与模型选择](START.md)\n\n"
            + re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH43.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "scratch39").chmod(0o755)
        for name, source in policies.items():
            if identity(path / name) != identity(source):
                raise ValueError("extraction mismatch")
            for h in HEROES:
                ref = baselines[name][h][0]
                command = "import sys;sys.path.insert(0,'.');import play;play.run()"
                x = json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "-I",
                            "-S",
                            "-c",
                            command,
                            h,
                            str(ref["opening"]),
                            "--model",
                            name,
                        ],
                        cwd=tmp,
                    )
                )
                if abs(x["complete_j"] - ref["complete_j"]) > 1e-10:
                    raise ValueError("full score mismatch")
                if abs(x["guarded"] - ref["guarded"]) > 1e-10:
                    raise ValueError("guard mismatch")
                target = 0.5 * (ref["won"] + ref["complete_j"])
                if name in ("random43", "victory43"):
                    target = ref["won"]
                elif name == "joy43":
                    target = 0.5 * ref["complete_j"]
                extra = (
                    0.5 * min(1, ref["cleared"] / 10) + 0.25 * min(2, ref["acts"])
                    if name in ("parent43", "practice43", "combine43")
                    else 0.0
                )
                if abs(x["training_return"] - target - extra) > 1e-12:
                    raise ValueError("milestone mismatch")
                if abs(x["terminal_reward"] - target) > 1e-12:
                    raise ValueError("reward mismatch")
                if (
                    any(
                        ref[k] != x[k]
                        for k in (
                            "hero",
                            "won",
                            "floor",
                            "joy",
                            "axes",
                            "extended",
                            "fights",
                            "acts",
                            "cleared",
                        )
                    )
                    or len(x["deck"]) != ref["size"]
                    or x["capped"] != bool(ref["cap"])
                ):
                    raise ValueError("mismatch on replay")
    dest.replace(final)
    print("verified", 2 * len(policies), digest(final))


if __name__ == "__main__":
    archive()
