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
from g49_bank import BASE as OUT
from g49_dose import install
from g49_eval import read
from g49_followup import install as followup
from g49_followup import study
from g49_play import ARMS, model, module_paths, policy
from g49_pre import pretraining
from g49_runner import BIN
from v8_collect import digest

QUICKSTART = """# Scratch 49 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在此目录运行，使用 uv 和 Python 3.11 或更高版本。默认使用辅助参照 ref49，仍未达到通关要求。

~~~sh
chmod +x routed49
uv run --no-project python play.py Ironclad 139306000
uv run --no-project python play.py Silent 139306000 --model joint49 --trace case.json
uv run --no-project python play.py Silent 139306000 --model joint49 --no-graph
~~~

| 模型 | 用途 |
| --- | --- |
| win49 · pre49 · strict49 | 从零纯胜负、仅爽预训、严格两阶段 |
| ref49 | 从零自训的辅助参照 |
| joy49 · two49 · joint49 | 在辅助参照上追加仅爽预训、严格微调或进度辅助微调 |
| early49 | 只用第一幕数据拟合增量 |
| draft49 · once49 · boss49 · turn49 · all49 | 抓牌、首个 Boss 决策、Boss 战、从首个 Boss 起、全部战斗 |
| blind49 · loud49 · x16_49 · x64_49 | 新增抓牌层图谱输入分别放大 0、4、16、64 倍 |
| full49 | 全程应用战斗与抓牌增量，仅独立追试 |
| strong49 | 联合增量分数翻倍 |

--no-graph 关闭推理时的图谱输入和显式偏置。blind49 仍读取上游图谱信号。--greedy 逐步选最高分。完整规则分见 complete_j，joy 为早期窗口分。

[实验报告](README.md)提供限制和复测结果。原自训权重在 weights/，新增双塔权重在 transfer/。运行包不修改游戏或助手。
"""


def archive():

    final = OUT / "Scratch49.zip"
    dest = final.with_suffix(".partial")
    install()
    policies = {k: policy(k) for k in ARMS}
    locks = json.loads(Path("results/graph49.json").read_text())["locks"]
    if any(digest(BIN) != v["runner"] for v in locks.values()):
        raise ValueError("different simulator")
    baselines = {k: read(k) for k in policies}
    models = {k: model(k) for k in policies}
    modules = {k: module_paths(k) for k in policies}
    with pretraining() as first:
        policies[first] = policy(first)
        models[first] = model(first)
        modules[first] = module_paths(first)
        baselines[first] = read(first)
    followup()
    follow = json.loads(Path("results/graph49-followup.json").read_text())["locks"]
    for name, header in follow.items():
        if name in locks:
            if locks[name] != header:
                raise ValueError("replication mismatch")
            continue
        locks[name] = header
        policies[name] = policy(name)
        models[name] = model(name)
        modules[name] = module_paths(name)
        baselines[name] = study(name, 1)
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
        for path in Path("results").glob("graph49*.json"):
            z.write(path)
        for doc in (
            "GRAPH49_PLAN.md",
            "joyrm/finish39.py",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        for k in ("joint", "early", "strict", "joy"):
            for f in (
                "combat.e2ew",
                "build.e2ew",
                "edges.json",
                "scratch.pt",
                "training.json",
            ):
                z.write(OUT / k / f, "transfer/" + k + "/" + f)
        z.writestr("START.md", QUICKSTART)
        z.write(BIN, "routed49")
        z.write("g49_demo.py", "play.py")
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
            + re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH49.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "routed49").chmod(0o755)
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
