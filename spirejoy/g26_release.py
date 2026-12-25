"""Local distribution from scratch, with self-contained scoring and checked simulator replays."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g26_build import BIN
from g26_eval import HEROES, MODELS, OUT, RESULT, TEST, identity, read
from v8_collect import digest


def archive():
    path = OUT / "Scratch26.zip"
    temp = path.with_suffix(".partial")
    summary = json.loads(RESULT.read_text())
    if not all(
        summary["locks"][k]["model"] == identity(OUT / name)
        for k, name in MODELS.items()
    ):
        raise ValueError("stale policy")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for f in [
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ]:
            z.write(Path("..") / f, f)
        text = Path("GRAPH26.md").read_text()
        base = (
            "https://github.com/Arlene036/SpireJoy/blob/codex/spire-toy-rlhf/spirejoy/"
        )
        for document in (
            "GRAPH25.md",
            "V8_FORK_RESULTS.md",
            "g26_model.py",
            "g26_train.py",
            "g26_eval.py",
            "g26_audit.py",
            "g26_release.py",
            "g26_build.py",
        ):
            text = text.replace(f"]({document})", f"]({base}{document})")
        z.writestr("README.md", text)
        z.write("results/graph26-audit.json")
        z.write("GRAPH26_PLAN.md")
        z.write(RESULT)
        z.write(BIN, "scratch26")
        z.write("g26_demo.py", "play.py")
        z.writestr("joyrm/__init__.py", "")
        z.write("joyrm/scratch26.py")
        code = Path("v9_score.py").read_text()
        z.writestr(
            "v9_score.py",
            "from collections import Counter, defaultdict, deque\n\n"
            + code[code.index("class Lots:") : code.index("def fights(")],
        )
        for key, name in MODELS.items():
            for f in (
                "edges.json",
                "off.json",
                "build.e2ew",
                "combat.e2ew",
                "scratch.pt",
            ):
                z.write(OUT / name / f, key + "/" + f)
    with TemporaryDirectory() as d:
        root = Path(d)
        with ZipFile(temp) as z:
            z.extractall(root)
        (root / "scratch26").chmod(0o755)
        assert digest(root / "scratch26") == digest(BIN)
        for key in MODELS:
            _, rows = read(key)
            for i, h in enumerate(HEROES):
                row = rows[i]
                if row["seed"] != TEST[0] or row["hero"] != h:
                    raise ValueError("wrong opening")
                # Use an isolated stdlib interpreter and explicitly bind the package root.
                command = "import sys;sys.path.insert(0,'.');import play;play.run()"
                got = json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "-I",
                            "-S",
                            "-c",
                            command,
                            h,
                            str(TEST[0]),
                            "--model",
                            key,
                        ],
                        cwd=root,
                    )
                )
                if (
                    any(
                        got[k] != row[k]
                        for k in (
                            "hero",
                            "seed",
                            "won",
                            "floor",
                            "axes",
                            "joy",
                            "fights",
                        )
                    )
                    or len(got["deck"]) != row["size"]
                ):
                    raise ValueError("round trip mismatch")
    temp.replace(path)
    print("verified", len(HEROES) * len(MODELS), digest(path))


if __name__ == "__main__":
    archive()
