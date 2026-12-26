"""Assemble the Apple Silicon experiment kit and replay every exported actor."""

import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g26_eval import HEROES, identity
from g46_data import OLD
from g46_play import actor as policy
from g47_eval import OUT, read
from g47_play import ARMS, config, model, module_paths
from g47_probes import install
from g47_runner import BIN
from v8_collect import digest

QUICKSTART = """# Scratch 47 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在此目录运行，使用 uv 和 Python 3.11 或更高版本。默认使用保留旧拿牌概率的实验组合，未达到通关要求。

~~~sh
chmod +x routed47
uv run --no-project python play.py Ironclad 137403000
uv run --no-project python play.py Silent 137403000 --model joint47 --trace case.json
uv run --no-project python play.py Silent 137403000 --model strict47 --no-graph
~~~

| 模型 | 用途 |
| --- | --- |
| win47 · joy47 · strict47 | 从零纯胜负、仅爽预训、严格两阶段 |
| parent47 | 自训辅助参照 |
| rank47 · gate47 · draft47 | 只换牌间排序、只换拿牌判断、两项均换 |
| boss47 | 只换 Boss 战动作 |
| joint47 · clear47 | 新抓牌加 Boss 战，后者只用单场胜负训练 Boss 修正 |
| off47 · unit47 · heavy47 | 联调版，牌间排序显式图谱系数 0、1、4 |
| coolBase47 · cool47 | 辅助参照和联调版，战斗温度 0.45 |
| carry47 | 保留原拿牌概率，更新牌间排序和 Boss 战 |
| carryOff47 · carryUnit47 · carryHeavy47 | 保留拿牌概率，牌间排序显式图谱系数 0、1、4 |
| carryCool47 | 同 carry47，战斗温度 0.45 |

仅在 joint47 下可加 --gate-test flat、matched 或 sharp，分别使用固定拿牌率、等均值校准和放大八倍差异的拿牌判断。

默认温度 1，--greedy 可切换为逐步选最高分。--no-graph 同时关闭边表和显式偏置。carryOff47 的拿牌概率仍受上游图谱影响。输出中的 complete_j 是全战斗窗口规则分，joy 是短窗口对照，won 是通关位。使用 --trace 新文件.json 另存模拟器事件。

[实验报告](README.md)提供限制和复测结果。PyTorch 权重在 weights/，各策略目录含实际使用的修正项和配置。运行包不修改游戏或助手。
"""


def archive():
    install()
    final = OUT / "Scratch47.zip"
    dest = final.with_suffix(".partial")
    policies = {k: policy(ARMS[k][0]) for k in ARMS}
    locks = json.loads(Path("results/graph47.json").read_text())["locks"]
    if any(digest(BIN) != v["runner"] for v in locks.values()):
        raise ValueError("different simulator")
    baselines = {k: read(k) for k in policies}
    cal = json.loads(Path("results/graph47-calibration.json").read_text())
    if (
        digest(OUT / "calibration/outcomes.json") != cal["outcomes"]
        or cal["reference"] != locks["joint47"]["model"]
        or cal["runner"] != digest(BIN)
    ):
        raise ValueError("calibration source mismatch")
    outcomes = json.loads((OUT / "calibration/outcomes.json").read_text())
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..") / f, f)
        for path in Path("results").glob("graph47*.json"):
            z.write(path)
        for doc in (
            "GRAPH47_PLAN.md",
            "joyrm/finish39.py",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        for k in ("rank", "gate", "boss", "clear"):
            for file in ("model.json", "training.json"):
                z.write(OUT / k / file, "heads/" + k + "/" + file)
        for probe in ("flat", "matched", "sharp"):
            src = OUT / "calibration" / (probe + ".json")
            if digest(src) != cal["fit"][probe]["model"]:
                raise ValueError("incorrect gate")
            z.write(src, "calibration/" + src.name)
        z.writestr("START.md", QUICKSTART)
        z.write(BIN, "routed47")
        z.write("g47_demo.py", "play.py")
        z.writestr("joyrm/__init__.py", "")
        src = Path("v9_score.py").read_text()
        z.writestr(
            "v9_score.py",
            "from collections import Counter,defaultdict,deque\n\n"
            + src[src.index("class Lots:") : src.index("def fights(")],
        )
        z.write(OLD / "content.json", "content.json")
        weights = set()
        for name, actor in policies.items():
            if model(name) != locks[name]["model"]:
                raise ValueError("incompatible readout")
            z.writestr(name + "/config.json", json.dumps(config(name)))
            for route, folder in module_paths(name).items():
                z.write(folder / "model.json", f"{name}/{route}.json")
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
            + re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH47.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "routed47").chmod(0o755)
        for name, source in policies.items():
            out = path / name
            if (
                json.loads((out / "config.json").read_text())
                != locks[name]["model"]["config"]
            ):
                raise ValueError("wrong routing")
            for route, checksum in locks[name]["model"]["parameters"].items():
                if digest(out / f"{route}.json") != checksum:
                    raise ValueError("head mismatch")
            if digest(path / "content.json") != digest(OLD / "content.json"):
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
        for probe in ("flat", "matched", "sharp"):
            for h in HEROES:
                ref = outcomes[probe][h][0]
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
                            "joint47",
                            "--gate-test",
                            probe,
                        ],
                        cwd=tmp,
                    )
                )
                if (
                    abs(x["complete_j"] - ref["complete_j"]) > 1e-10
                    or x["floor"] != ref["floor"]
                    or x["won"] != ref["won"]
                    or x["gate_test"] != probe
                    or len(x["deck"]) != ref["size"]
                ):
                    raise ValueError("calibration mismatch on replay")
    dest.replace(final)
    print("verified", 2 * (len(policies) + 3), digest(final))


if __name__ == "__main__":
    archive()
