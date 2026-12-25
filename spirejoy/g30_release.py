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
from g30_eval import OUT, POLICIES, read
from g30_pair_eval import read as confirm_rows
from v8_collect import digest


def archive():
    final = OUT / "Scratch30.zip"
    dest = final.with_suffix(".partial")
    policies = dict(POLICIES)
    baselines = {k: read(k) for k in policies if k != "pre"}
    main = json.loads(Path("results/graph30.json").read_text())
    baselines["pre"] = baselines["win"] if main["win_equal_pre"] else read("pre")
    locks = main["locks"]
    locks.setdefault("pre", locks["win"])
    follow = json.loads(Path("results/graph30-follow.json").read_text())
    transfer = json.loads(Path("results/graph30-transfer.json").read_text())
    for key in policies:
        if key != "pre" and follow[key]["lock"] != locks[key]:
            raise ValueError("changed follow-up policy")
        if transfer["locks"][key] != locks[key]:
            raise ValueError("different fixed states")
    POLICIES["rank"] = OUT / "rank" / "step64"
    try:
        baselines["rank"] = confirm_rows("rank")
        policies["rank"] = POLICIES["rank"]
    finally:
        del POLICIES["rank"]
    locks["rank"] = json.loads(Path("results/graph30-pair.json").read_text())["locks"][
        "rank"
    ]["evaluation"]
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..") / f, f)
        for path in Path("results").glob("graph30*.json"):
            z.write(path)
        for doc in (
            "GRAPH30_PLAN.md",
            "GRAPH30_PAIR_PLAN.md",
            "joyrm/combat28.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
        ):
            z.write(doc)
        z.write(BIN, "scratch30")
        z.write("g30_demo.py", "play.py")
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
            re.sub(r"\]\(([^)]+)\)", relink, Path("GRAPH30.md").read_text()),
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with ZipFile(dest) as z:
            z.extractall(tmp)
        (path / "scratch30").chmod(0o755)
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
