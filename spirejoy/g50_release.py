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
from g49_runner import BIN
from g50_bank import BASE as OUT
from g50_eval import lock, read
from g50_followup import install, study
from g50_play import ARMS, model, module_paths, policy
from v8_collect import digest

QUICKSTART = """# Scratch 50 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在此目录运行，使用 uv 和 Python 3.11 或更高版本。默认使用辅助参照 ref50，仍未达到通关要求。

~~~sh
chmod +x routed50
uv run --no-project python play.py Ironclad 140300000
uv run --no-project python play.py Silent 140300000 --model sequence50 --trace case.json
uv run --no-project python play.py Silent 140300000 --model sequence50 --no-graph
uv run --no-project python play.py Silent 140300000 --model sequence50 --graph-gain 4
~~~

| 模型 | 用途 |
| --- | --- |
| win50 · strict50 | 随机初始化，纯胜负 PPO 与两阶段 PPO |
| first50 · mixed50 | 只练首步与混合后续动作的追试 |
| ref50 | 辅助训练的自训参照 |
| control50 · reach50 | 常规分叉与加入后期分叉 |
| local50 · sequence50 | 单场训练目标与回合试走数据 |
| turn50 | 只开 sequence50 的战斗增量 |
| blind50 · heavy50 | 新抓牌层图谱输入乘 0 或 16，上游保留 |
| scale50 · boost50 | sequence50 或 reach50 的双塔增量乘 4 |

--no-graph 关闭推理时的图谱输入和显式偏置。blind50 仍读取上游图谱信号。--greedy 逐步选最高分。完整规则分见 complete_j，joy 为早期窗口分。

[实验报告](README.md)提供限制和复测结果。原自训权重在 weights/，新增双塔权重在 transfer/。运行包不修改游戏或助手。
"""


def archive():

    final = OUT / "Scratch50.zip"
    dest = final.with_suffix(".partial")
    locks = json.loads(Path("results/graph50.json").read_text())["locks"]
    install()
    repeat = json.loads(Path("results/graph50-followup.json").read_text())["locks"]
    if any(repeat[k] != v for k, v in locks.items() if k in repeat):
        raise ValueError("reference changed")
    baselines = {k: read(k) for k in locks}
    baselines.update({k: study(k, 1) for k in repeat if k not in locks})
    locks.update(repeat)
    if any(lock(k) != v for k, v in locks.items()):
        raise ValueError("invalid actor")
    policies = {k: policy(k) for k in ARMS}
    if any(digest(BIN) != v["runner"] for v in locks.values()):
        raise ValueError("different simulator")
    models = {k: model(k) for k in policies}
    modules = {k: module_paths(k) for k in policies}
    if set(policies) != set(locks):
        raise ValueError("missing policy")
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..") / f, f)
        for path in Path("results").glob("graph50*.json"):
            z.write(path)
        for doc in (
            "GRAPH50_PLAN.md",
            "GRAPH50_PROBE.md",
            "joyrm/finish39.py",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        for k in ("sequence", "reach", "control", "local", "first", "mixed"):
            for f in (
                "combat.e2ew",
                "build.e2ew",
                "edges.json",
                "scratch.pt",
                "training.json",
            ):
                z.write(OUT / k / f, "transfer/" + k + "/" + f)
        z.writestr("START.md", QUICKSTART)
        z.write(BIN, "routed50")
        z.write("g50_demo.py", "play.py")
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
            if models[name] != locks[name]["model"]:
                raise ValueError("incompatible readout")
            z.writestr(name + "/config.json", json.dumps(models[name]["config"]))
            for route, folder in modules[name].items():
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
            + re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH50.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "routed50").chmod(0o755)
        for name, source in policies.items():
            out = path / name
            part = models[name]["config"]["part"]
            if (
                part
                and identity(path / "transfer" / part)
                != locks[name]["model"]["transfer"]
            ):
                raise ValueError("transfer checkpoint mismatch")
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
    dest.replace(final)
    print("verified", 2 * len(policies), digest(final))


if __name__ == "__main__":
    archive()
