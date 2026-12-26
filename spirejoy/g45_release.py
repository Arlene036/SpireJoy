"""Assemble the Apple Silicon experiment kit and replay every exported actor."""

import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g26_eval import HEROES, identity
from g45_eval import OUT, read
from g45_play import ARMS, model
from g45_play import base as source_policy
from g45_runner import BIN
from g45_scale import probes
from v8_collect import digest

QUICKSTART = """# Scratch 45 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在此目录运行，使用 uv 和 Python 3.11 或更高版本。默认使用联调版。无须启动游戏。

~~~sh
chmod +x routed45
uv run --no-project python play.py Ironclad 135303000
uv run --no-project python play.py Silent 135303000 --model joint45 --trace case.json
uv run --no-project python play.py Silent 135303000 --model strict45 --no-graph
~~~

| 模型 | 用途 |
| --- | --- |
| win45 | 从零纯胜负 |
| joy45 | 仅爽预训 |
| strict45 | 严格两阶段 |
| parent45 | 自训的双塔起点 |
| turn45 | 仅战术修正 |
| relative45 | 相对排序战术修正 |
| clear45 | 单场胜负修正 |
| mixed45 | 单场胜负和规则分修正 |
| draft45 | 仅抓牌修正 |
| blind45 | 仅抓牌修正，修正项不读图 |
| shift45 | 抓牌相对排序 |
| joint45 | 战术和抓牌共同启用 |
| heavy45 | 联调后把显式图谱权重放大四倍 |
| zeroInput45 | 联调后仅把抓牌修正项的图谱输入清零 |
| off45 | 联调后关图 |
| combinedBlind45 | 战术和抓牌共同启用，修正项不读图 |

输出中的 complete_j 是全战斗窗口规则分，joy 是短窗口对照，won 是通关位。实验尚未通关。默认温度 1，--greedy 可切换为逐步选最高分。使用 --trace 新文件.json 另存模拟器事件。

[实验报告](README.md)提供限制和复测结果。PyTorch 权重在 weights/，各策略目录包含实际执行的分支、图谱系数和数值投影。运行包不修改游戏或助手。
"""


def archive():
    probes()
    final = OUT / "Scratch45.zip"
    dest = final.with_suffix(".partial")
    policies = {k: source_policy(a[0]) for k, a in ARMS.items()}
    locks = json.loads(Path("results/graph45.json").read_text())["locks"]
    if any(digest(BIN) != v["runner"] for v in locks.values()):
        raise ValueError("different simulator")
    baselines = {k: read(k) for k in policies}
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..") / f, f)
        for path in Path("results").glob("graph45*.json"):
            z.write(path)
        for doc in (
            "GRAPH45_PLAN.md",
            "joyrm/finish39.py",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        z.writestr("START.md", QUICKSTART)
        z.write(BIN, "routed45")
        z.write("g45_demo.py", "play.py")
        z.writestr("joyrm/__init__.py", "")
        src = Path("v9_score.py").read_text()
        z.writestr(
            "v9_score.py",
            "from collections import Counter,defaultdict,deque\n\n"
            + src[src.index("class Lots:") : src.index("def fights(")],
        )
        z.write(OUT / "content.json", "content.json")
        weights = set()
        for name, actor in policies.items():
            if model(name) != locks[name]["model"]:
                raise ValueError("incompatible readout")
            for route, key in zip(("turn", "draft"), ARMS[name][1:], strict=True):
                if key:
                    z.write(OUT / key / "model.json", f"{name}/{route}.json")
            b, d, t, c = actor
            for path, f, filename in (
                (b, "build.e2ew", "build.e2ew"),
                (d, "build.e2ew", "draft.e2ew"),
                (t, "combat.e2ew", "combat.e2ew"),
                (d, "edges.json", "edges.json"),
                (d, "off.json", "off.json"),
            ):
                z.write(path / f, name + "/" + filename)
            if c:
                z.write(c / "combat.e2ew", name + "/choice/combat.e2ew")
                z.write(
                    c / "numeric.json",
                    name + "/choice/numeric.json",
                )
            ids = []
            for p in actor:
                if not p:
                    ids.append(None)
                    continue
                wid = digest(p / "scratch.pt")
                ids.append(wid)
                if wid not in weights:
                    z.write(p / "scratch.pt", "weights/" + wid + ".pt")
                    weights.add(wid)
            z.writestr(
                name + "/tensors.json",
                json.dumps(
                    dict(zip(("build", "draft", "turn", "choice"), ids, strict=True))
                ),
            )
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
            + re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH45.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "routed45").chmod(0o755)
        for name, source in policies.items():
            out = path / name
            for route, key in zip(("turn", "draft"), ARMS[name][1:], strict=True):
                if (
                    key
                    and digest(out / f"{route}.json")
                    != locks[name]["model"]["extra"][key]
                ):
                    raise ValueError("head mismatch")
            if digest(path / "content.json") != digest(OUT / "content.json"):
                raise ValueError("content mismatch")
            b, d, t, c = source
            numeric = digest(c / "numeric.json") if c else None
            if (
                identity(out)
                != {
                    "build": identity(b)["build"],
                    "combat": identity(t)["combat"],
                    "edges": identity(d)["edges"],
                }
                or digest(out / "draft.e2ew") != identity(d)["build"]
                or (
                    c
                    and (
                        numeric != digest(out / "choice/numeric.json")
                        or digest(out / "choice/combat.e2ew") != identity(c)["combat"]
                    )
                )
            ):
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
