"""Assemble the Apple Silicon experiment kit and replay every exported actor."""

import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g26_eval import HEROES, identity
from g30_build import BIN
from g34_design import ARMS
from g34_eval import OUT, POLICIES, read
from v8_collect import digest


def archive():
    final = OUT / "Scratch34.zip"
    dest = final.with_suffix(".partial")
    policies = {k: POLICIES[k] for k in ARMS}
    main = json.loads(Path("results/graph34.json").read_text())
    locks = main["locks"]
    if not main["win_equal_pre"]:
        policies["pre"] = POLICIES["pre"]
    if digest(BIN) != locks["horizon"]["source"][str(BIN)]:
        raise ValueError("wrong inference executable")
    baselines = {
        k: read("pre" if k == "win" and main["win_equal_pre"] else k) for k in policies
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
        for path in Path("results").glob("graph34*.json"):
            z.write(path)
        for doc in (
            "GRAPH34_PLAN.md",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        z.write(BIN, "scratch34")
        z.write("g34_demo.py", "play.py")
        source = Path("g34_credit.py").read_text()
        z.writestr(
            "g34_credit.py",
            source[source.index("def bonus") : source.index("def best")],
        )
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
            if s == "../README.md":
                return "](" + base.removesuffix("spirejoy/") + "README.md)"
            return (
                "]("
                + (s if s.startswith("http") or s in z.namelist() else base + s)
                + ")"
            )

        z.writestr(
            "README.md",
            re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH34.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "scratch34").chmod(0o755)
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
                target = (x["won"] + x["extended"]) * 0.5
                if name == "win":
                    target = x["won"]
                elif name in ("bridge", "pre"):
                    target += 0.15 * ref["elite_clear"] + 0.35 * ref["act1"]
                else:
                    target += (
                        0.1 * ref["act1"]
                        + 0.2 * ref["act2"]
                        + 0.2 * max(0, min(1, (ref["floor"] - 1) / 48))
                    )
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
