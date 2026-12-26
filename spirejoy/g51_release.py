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
from g51_bank import ROOT as OUT
from g51_clean import ARMS, lock, model, module_paths, policy, read
from g51_infer import BIN
from v8_collect import digest

QUICKSTART = """# Scratch 51 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在此目录运行。默认 two51 是纯终局两阶段 PPO 实验，仅供研究。

~~~sh
chmod +x routed51
uv run --no-project python play.py Ironclad 142300000
uv run --no-project python play.py Silent 142300000 --model pre51
uv run --no-project python play.py Silent 142300000 --model two51 --boost-graph
uv run --no-project python play.py Silent 142300000 --model free51 --no-graph
uv run --no-project python play.py Silent 142300000 --model free51 --graph-gain 4
uv run --no-project python play.py Silent 142300000 --model freeplan51 --trace case.json
~~~

| 选项 | 用途 |
| --- | --- |
| victory51 · pre51 · two51 | 同一个新随机起点，纯胜负、仅爽、仅爽后通关加爽 |
| win51 · strict51 | 另一随机起点的纯胜负和两阶段对照 |
| ref51 | 带进度训练的自训参照 |
| limited51 · free51 | 有限修正与独立战斗排序 |
| primary51 · combat51 | 二次选择交回参照，或抓牌交回参照 |
| cold51 | 仅将 free51 的战斗温度改为 0.25 |
| blind51 · heavy51 | 关闭 free51 推理图谱或将显式系数设为 4 |
| mainplan51 · plan51 | 在 ref51 上试算普通出牌或全部战斗选择 |
| freeplan51 | 在 free51 上试算全部战斗选择 |

后三种试算方案有额外模拟权限。--greedy 改变采样，完整规则分见 complete_j，joy 为早期窗口分。运行包不修改游戏或助手。权重在 weights/ 和 transfer/。详见[实验报告](README.md)。
"""


def archive():

    final = OUT / "Scratch51.zip"
    dest = final.with_suffix(".partial")
    locks = json.loads(Path("results/graph51.json").read_text())["locks"]
    baselines = {k: read(k) for k in locks}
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
        for path in Path("results").glob("graph51*.json"):
            z.write(path)
        for doc in (
            "GRAPH51_PLAN.md",
            "g51_runner.py",
            "joyrm/finish39.py",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        for k in ("free", "limited", "cold"):
            for f in (
                "combat.e2ew",
                "build.e2ew",
                "edges.json",
                "scratch.pt",
                "training.json",
            ):
                z.write(OUT / k / f, "transfer/" + k + "/" + f)
        z.writestr("START.md", QUICKSTART)
        z.write(BIN, "routed51")
        z.write("g51_demo.py", "play.py")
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
            if name == "two51":
                w = json.loads((d / "edges.json").read_text())["coefficients"]
                z.writestr(
                    "two51/boost.json", json.dumps({"coefficients": [4 * a for a in w]})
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
            + re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH51.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "routed51").chmod(0o755)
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
