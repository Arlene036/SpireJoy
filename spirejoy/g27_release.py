"""Assemble the Apple Silicon experiment kit and replay every exported actor."""

import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g26_eval import HEROES, identity
from g27_build import BIN
from g27_cross import GRID, crossed, key
from g27_cross import read as cross_read
from g27_eval import POLICIES, read
from g27_rollout import OUT
from v8_collect import digest


def archive():
    final = OUT / "Scratch27.zip"
    dest = final.with_suffix(".partial")
    policies = {k: POLICIES[k] for k in ("curriculum", "strict", "win", "mid", "fight")}
    baselines = {k: read(k) for k in policies}
    main = json.loads(Path("results/graph27.json").read_text())
    extra = json.loads(Path("results/graph27-cross.json").read_text())
    menus = json.loads(Path("results/graph27-menus.json").read_text())
    if menus["locks"] != extra["locks"]:
        raise ValueError("mismatched menu panel")
    for a, on in GRID:
        policies[key(a, on)] = crossed(a, on)
        baselines[key(a, on)] = cross_read(a, on)
    locks = main["locks"] | extra["locks"]
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..") / f, f)
        for path in Path("results").glob("graph27*.json"):
            z.write(path)
        for doc in ("GRAPH27_PLAN.md", "GRAPH27_GRAPH.md", "joyrm/scratch27.py"):
            z.write(doc)
        z.write(BIN, "scratch27")
        z.write("g27_demo.py", "play.py")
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
        for name, folder in {
            "curriculum": policies["curriculum"],
            "strict": policies["strict"],
            "blind": OUT / "blind/final",
            "strong": OUT / "strong/final",
            "win": policies["win"],
        }.items():
            z.write(folder / "scratch.pt", "weights/" + name + ".pt")
        base = (
            "https://github.com/Arlene036/SpireJoy/blob/codex/spire-toy-rlhf/spirejoy/"
        )

        def relink(m):
            s = m.group(1)
            return (
                "]("
                + (s if s.startswith("http") or s in z.namelist() else base + s)
                + ")"
            )

        z.writestr(
            "README.md",
            re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH27.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "scratch27").chmod(0o755)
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
                if (
                    any(
                        ref[k] != x[k]
                        for k in (
                            "hero",
                            "won",
                            "floor",
                            "joy",
                            "axes",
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
