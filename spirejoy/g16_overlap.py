"""Build a separate evaluation reader for overlapping plays from the pinned Joy17 archive.

The original training archive and all simulator records remain immutable.
Only the two parsers which still assume strict nesting are changed.
"""

import hashlib
import json
import runpy
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo

BASE = Path("runs/g16")
ROOT = BASE / "uid"
PACKAGE = BASE / "JoyRM-17-uid.pyz"
PIN = Path("results/graph16-reader.json")
TASKS = (
    "g16_zero",
    "g16_eval",
    "g16_secondary",
    "g16_matched",
    "g16_release",
    "g16_witness",
)
PATCHES = {
    "joyrm/realized.py": (
        """            if not stack or node.uid != a[1]:
                raise ValueError("unmatched play in terminal evidence")
            stack.pop().end = i""",
        """            for j in range(len(stack)-1, -1, -1):
                if stack[j].uid == a[1]:
                    stack.pop(j).end = i
                    break
            else:
                raise ValueError("unmatched play in terminal evidence")""",
    ),
    "joyrm/wake.py": (
        """            row = stack.pop()
            if row["uid"] != a[1]:
                raise ValueError("unbalanced play")""",
        """            for j in range(len(stack)-1, -1, -1):
                if stack[j]["uid"] == a[1]:
                    row = stack.pop(j)
                    break
            else:
                raise ValueError("unbalanced play")""",
    ),
}


def patched(files):
    data = files.copy()
    for name, (old, new) in PATCHES.items():
        if data[name].count(old.encode()) != 1:
            raise ValueError("unexpected reader source")
        data[name] = data[name].replace(old.encode(), new.encode())
    return data


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    import joy17_rewards
    from junction_data import write

    original = joy17_rewards.check()
    data = patched(joy17_rewards.files())
    with ZipFile(PACKAGE, "w") as archive:
        for name, blob in sorted(data.items()):
            archive.writestr(ZipInfo(name), blob)
            if name.startswith("joyrm/"):
                dst = ROOT / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(blob)
    write(
        PIN,
        {
            "training": original,
            "evaluation": fingerprint(PACKAGE),
            "changed": sorted(PATCHES),
        },
    )


def check():
    if json.loads(PIN.read_text())["evaluation"] != fingerprint(PACKAGE):
        raise ValueError("changed UID reader")
    with ZipFile(PACKAGE) as archive:
        for name in archive.namelist():
            if name.startswith("joyrm/") and (ROOT / name).read_bytes() != archive.read(
                name
            ):
                raise ValueError("different evaluator sources")


def activate():
    import joyrm

    if "joyrm.realized" in sys.modules or "joyrm.wake" in sys.modules:
        raise ValueError("install the parser before importing the scorer")
    joyrm.__path__.insert(0, str((ROOT / "joyrm").resolve()))


if __name__ == "__main__":
    task = sys.argv.pop(1)
    if task == "build":
        build()
    elif task in TASKS:
        check()
        activate()
        runpy.run_module(task, run_name="__main__")
    else:
        raise ValueError("unknown evaluation")
