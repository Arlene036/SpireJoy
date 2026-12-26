"""Create an offline bundle and replay each actor on both heroes after extraction."""

import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import g52_isolate as isolate
from g26_eval import HEROES
from g52_infer import BIN
from g52_more import EXTRA, command, header
from g52_play import BASE, TEST, lock, setup
from g52_report import load
from v8_collect import digest

START = """# Scratch 52 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后从这个目录运行，不写入游戏。研究版尚未通关。默认 tuned52 是额外练习后联合 PPO 的版本。

~~~sh
chmod +x split52
uv run --no-project python play.py Ironclad 144300000
uv run --no-project python play.py Silent 144300000 --model two51
uv run --no-project python play.py Silent 144300000 --model tunedoff52
uv run --no-project python play.py Silent 144300000 --model tunedplan52 --trace example.json
~~~

two51 为纯终局两阶段。split52 是加练后、PPO 微调前的快照。equal52 用所有动作同分时均分的训练目标。tunedoff52 关闭微调版图谱。tunedplan52 额外使用模拟器试算。其他配置见 actors.json 与 README.md。输出 complete_j 是规则代理。--trace 可选，保留终局战斗事件和每次选牌，使用新的文件名。
"""


def archive():
    final = BASE / "Scratch52.zip"
    dest = final.with_suffix(".partial")
    report = json.loads(Path("results/graph52.json").read_text())
    keys = report["locks"]
    actors = {}
    expected = {}
    files = {}

    def register(f):
        target = "weights/" + digest(f)[:20] + f.suffix
        if target in files and digest(files[target]) != digest(f):
            raise ValueError("filename collision")
        files[target] = f
        return target

    checks = json.loads(Path("results/graph52-isolate.json").read_text())
    if checks["source"] != isolate.prepare():
        raise ValueError("graph control changed")
    for key in [*keys, *isolate.KEYS]:
        if key in isolate.KEYS:
            cmd, env = isolate.command(key, "Silent", TEST[0])
            p = BASE / (key + ".out")
            if digest(p) != checks["data"][key]:
                raise ValueError("graph data changed")
            expected[key] = {
                x["hero"]: x
                for x in json.loads(p.read_text())
                if x["opening"] == TEST[0]
            }
        else:
            actor = header(key) if key in EXTRA else lock(key)
            if actor != keys[key]:
                raise ValueError("actor changed")
            cmd, env = (command if key in EXTRA else setup)(key, "Silent", TEST[0])
            expected[key] = {h: items[0] for h, items in load(key).items()}
        options = {
            k: env[k]
            for k in (
                "SPIRE_TEMP47",
                "SPIRE_STREAM",
                "SPIRE_BLIND51",
                "SPIRE_GATE52",
                "VECLIB_MAXIMUM_THREADS",
            )
            if k in env
        }
        actors[key] = {
            "build": register(cmd[1]),
            "combat": register(cmd[2]),
            "draft": register(cmd[-1]),
            "graph": register(Path(env["SPIRE_RELATION"])),
            "env": options,
        }

    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..") / f, f)
        for p in (
            "GRAPH52_PLAN.md",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
            "results/graph52.json",
            "results/graph52-audit.json",
            "results/graph52-isolate.json",
            "results/graph52-channels.json",
        ):
            z.write(p)
        z.write(BIN, "split52")
        z.write("g52_demo.py", "play.py")
        z.writestr("actors.json", json.dumps(actors, indent=2))
        z.writestr("START.md", START)
        for target, f in files.items():
            z.write(f, target)
        z.writestr("joyrm/__init__.py", "")
        src = Path("v9_score.py").read_text()
        z.writestr(
            "v9_score.py",
            "from collections import Counter,defaultdict,deque\n\n"
            + src[src.index("class Lots:") : src.index("def fights(")],
        )
        base = "https://github.com/Arlene036/SpireJoy/blob/codex/spire-toy-rlhf/"

        def url(m):
            s = m.group(1)
            if s.startswith("../"):
                s = base + s[3:]
            elif not s.startswith(("http", "#")) and s not in z.namelist():
                s = base + "spirejoy/" + s
            return "](" + s + ")"

        z.writestr(
            "README.md",
            "[离线运行](START.md)\n\n"
            + re.sub(r"\]\(([^)]+)\)", url, Path("GRAPH52.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (folder / "split52").chmod(0o755)
        if any(digest(folder / name) != digest(p) for name, p in files.items()):
            raise ValueError("bad tensor export")
        for key in actors:
            for h in HEROES:
                r = expected[key][h]
                data = json.loads(
                    subprocess.check_output(
                        [sys.executable, "play.py", h, str(TEST[0]), "--model", key],
                        cwd=tmp,
                        timeout=180,
                    )
                )
                if (
                    any(data[k] != r[k] for k in ("won", "floor", "picks"))
                    or abs(data["complete_j"] - r["complete_j"]) > 1e-10
                ):
                    raise ValueError(("different rollout", key, h))
    dest.replace(final)
    print(final, 2 * len(actors), digest(final))


if __name__ == "__main__":
    archive()
