"""Build a deterministic, standalone JoyRM 3 executable with the standard library."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZipInfo

HOME = Path(__file__).resolve().parent
ENTRY = """from importlib.resources import as_file, files
import sys
from joyrm.__main__ import main

with as_file(files("joyrm").joinpath("model.json")) as model:
    sys.argv[1:1]=["--model",str(model)]
    main()
"""


def sources():
    # Exclude the simulator, NumPy calibration and actor code in v9_score.
    src = (HOME.parent / "v9_score.py").read_text(encoding="utf-8")
    ledger = src[src.index("class Lots:") : src.index("def fights(")]
    yield (
        "v9_score.py",
        ("from collections import Counter, defaultdict, deque\n\n" + ledger).encode(),
    )
    yield "__main__.py", ENTRY.encode()
    for name in (
        "__init__.py",
        "__main__.py",
        "model.json",
        "evidence.py",
        "realized.py",
        "review.py",
        "reuse.py",
    ):
        yield "joyrm/" + name, (HOME / name).read_text(encoding="utf-8").encode()


def build(path):
    path = Path(path).resolve()
    if path.suffix != ".pyz":
        raise ValueError("expected .pyz output")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp) / path.name
        with ZipFile(dest, "w") as z:
            for name, payload in sorted(sources()):
                item = ZipInfo(name)
                item.create_system = 3
                item.external_attr = 0o100644 << 16
                z.writestr(item, payload)
        verify(dest)
        # Synthetic, score-independent CLI smoke test. Never sent to a learner.
        payload = {"deck": ["INFLAME", "TWIN_STRIKE"], "bosses": {}, "won": False}
        row = json.loads(
            subprocess.check_output(
                [sys.executable, "-I", "-S", str(dest)],
                cwd=tmp,
                env={"PATH": os.defpath},
                input=json.dumps(payload).encode(),
            )
        )
        if row["version"] != "JoyRM/3" or row["reward"] != 0 or row["build"] <= 0:
            raise ValueError("standalone model failed")
        dest.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path):
    with ZipFile(path) as z:
        expected = dict(sources())
        if sorted(expected) != sorted(z.namelist()) or any(
            z.read(k) != v for k, v in expected.items()
        ):
            raise ValueError("changed standalone runtime")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    print(build(cli.parse_args().output))
