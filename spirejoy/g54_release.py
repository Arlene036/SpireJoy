"""Create an offline bundle and replay each actor on both heroes after extraction."""

import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import g54_eval
from g26_eval import HEROES
from g54_runner import BIN
from v8_collect import digest

START = """# Scratch 54 · 离线试跑

适用于 Apple Silicon 的 macOS。解压后在目录内运行，不连接游戏。默认 full 使用自训策略、地图模型与两回合战斗试算。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 149100000
uv run --no-project python play.py Silent 149100000 --model strict
uv run --no-project python play.py Silent 149100000 --model off
uv run --no-project python play.py Silent 149100000 --model joint --trace example.json
~~~

strict 为纯终局两阶段，win 是同起点纯胜负。off 只关闭推理期图谱。joint 使用和 full 相同的模型，关闭战斗试算。off 与 joint 配对。guided 使用两回合试算，但这次追加训练只用了爽感和战斗试算。其他配置见 actors.json 与 README.md。输出 complete_j 是规则代理。--trace 可选，保留终局战斗事件和每次选牌，请使用新的文件名。
"""


def archive(
    study=g54_eval,
    version=54,
    guide=START,
    extra=(),
    *,
    binary=BIN,
    graph_variants=(),
    checkpoints=None,
    primary="full",
):
    file, read, settings, stamp = study.file, study.read, study.settings, study.stamp
    base_dir, opening = study.BASE, study.TEST[0]
    final = base_dir / f"Scratch{version}.zip"
    dest = final.with_suffix(".partial")
    report = json.loads(Path(f"results/graph{version}.json").read_text())
    usage = json.loads(Path(f"results/graph{version}-usage.json").read_text())
    if any(report["files"][k] != x["records"] for k, x in usage.items()):
        raise ValueError("usage records changed")
    probes = json.loads(Path(f"results/graph{version}-choices.json").read_text())
    if (
        probes["source"] != report["files"][primary]
        or digest(Path(f"results/graph{version}-audit.json")) != report["audit"]
    ):
        raise ValueError("changed post-hoc evidence")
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

    # Optional checkpoints carry their own manifest and use the same replay checks.
    extra_keys = checkpoints or {}
    if set(extra_keys).intersection(keys):
        raise ValueError("duplicate checkpoint")
    for key in (*keys, *extra_keys):
        if key in extra_keys:
            cmd, env, samples = extra_keys[key]
        else:
            if stamp(key) != keys[key] or digest(file(key)) != report["files"][key]:
                raise ValueError("actor or record changed")
            cmd, env = settings(key, "Silent", opening, audit=False)
            samples = read(key)
        expected[key] = {h: items[0] for h, items in samples.items()}
        options = {
            k: env[k]
            for k in (
                "SPIRE_TEMP47",
                "SPIRE_STREAM",
                "SPIRE_BLIND51",
                "SPIRE_EXTRA54",
                "SPIRE_CANCEL56",
                "SPIRE_FAMILIES60",
                "SPIRE_CARD_TEMP69",
                "SPIRE_GATE52",
                "SPIRE_KIND53",
                "SPIRE_COPIES98",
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

        if cmd[5] == "eval":
            actors[key]["mode"] = "eval"
        elif cmd[5] != "cal":
            raise ValueError("unknown sampling mode")
        if "SPIRE_NAV53" in env:
            actors[key]["navigation"] = register(Path(env["SPIRE_NAV53"]))
        if "SPIRE_TAKE74" in env:
            actors[key]["take"] = register(Path(env["SPIRE_TAKE74"]))
    for key, parent, graph, reference in graph_variants:
        if key in actors or set(reference) != set(HEROES):
            raise ValueError("invalid additional graph variant")
        actors[key] = dict(actors[parent], graph=register(graph))
        expected[key] = reference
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
            f"GRAPH{version}_PLAN.md",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
            f"results/graph{version}.json",
            f"results/graph{version}-audit.json",
            f"results/graph{version}-usage.json",
            f"results/graph{version}-choices.json",
            *extra,
        ):
            z.write(p)
        z.write(binary, "horizon54")
        if primary not in actors:
            raise ValueError("invalid primary actor")
        z.write("g54_demo.py", "play.py")
        z.writestr("default.json", json.dumps(primary))
        z.writestr("actors.json", json.dumps(actors, indent=2))
        z.writestr("START.md", guide)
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
            + re.sub(r"\]\(([^)]+)\)", url, Path(f"GRAPH{version}.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (folder / "horizon54").chmod(0o755)
        if any(digest(folder / name) != digest(p) for name, p in files.items()):
            raise ValueError("bad tensor export")
        for key in actors:
            for h in HEROES:
                r = expected[key][h]
                data = json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "play.py",
                            h,
                            str(r.get("opening", opening)),
                            "--model",
                            key,
                        ],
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
