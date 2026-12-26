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
from g48_data import OUT
from g48_eval import read
from g48_followup import install, study
from g48_play import ARMS, config, model, module_paths, policy
from g48_runner import BIN
from v8_collect import digest

QUICKSTART = """# Scratch 48 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在此目录运行，使用 uv 和 Python 3.11 或更高版本。默认使用辅助参照 parent48，未达到通关要求。

~~~sh
chmod +x routed48
uv run --no-project python play.py Ironclad 138301000
uv run --no-project python play.py Silent 138301000 --model joint48 --trace case.json
uv run --no-project python play.py Silent 138301000 --model strict48 --no-graph
~~~

| 模型 | 用途 |
| --- | --- |
| win48 · joy48 · strict48 | 从零纯胜负、仅爽预训、严格两阶段 |
| parent48 | 自训辅助参照 |
| combat48 · short48 | 跨战斗目标或单场目标，仅调整战斗 |
| route48 · accept48 | 仅调整路线和营火，或仅调整是否拿牌 |
| joint48 · noGate48 · near48 | 全部调整、保留旧拿牌概率、改用单场战斗目标 |
| off48 · heavy48 | 联调版，牌间显式图谱系数 0、4 |
| trust48 | 新开局追试，仅换战斗目标分布 |
| coldRef48 · cold48 | 辅助参照与联调版，战斗温度 0.45 |

--no-graph 同时关闭边表与显式偏置。off48 仍读取上游图谱信号。--greedy 逐步选最高分。完整规则分见 complete_j，joy 为早期窗口分。

[实验报告](README.md)提供限制和复测结果。PyTorch 权重在 weights/，各策略目录含实际使用的修正项和配置。运行包不修改游戏或助手。
"""


def archive():

    final = OUT / "Scratch48.zip"
    dest = final.with_suffix(".partial")
    install()
    policies = {k: policy(k) for k in ARMS}
    locks = json.loads(Path("results/graph48.json").read_text())["locks"]
    locks["trust48"] = json.loads(Path("results/graph48-followup.json").read_text())[
        "locks"
    ]["trust48"]
    if any(digest(BIN) != v["runner"] for v in locks.values()):
        raise ValueError("different simulator")
    baselines = {k: read(k) if k != "trust48" else study(k, 1) for k in policies}
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..") / f, f)
        for path in Path("results").glob("graph48*.json"):
            z.write(path)
        for doc in (
            "GRAPH48_PLAN.md",
            "joyrm/finish39.py",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        for k in ("build", "long", "short", "accept", "trust"):
            for file in ("model.json", "training.json"):
                z.write(OUT / k / file, "heads/" + k + "/" + file)
        z.writestr("START.md", QUICKSTART)
        z.write(BIN, "routed48")
        z.write("g48_demo.py", "play.py")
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
            + re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH48.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "routed48").chmod(0o755)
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
    dest.replace(final)
    print("verified", 2 * len(policies), digest(final))


if __name__ == "__main__":
    archive()
