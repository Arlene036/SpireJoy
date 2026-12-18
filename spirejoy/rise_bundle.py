"""Build a standalone JoyRM 4 zipapp without changing the frozen v3 runtime."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from joyrm.bundle import sources
from joyrm.rise import reviewable
from rise_capture import ROOT

PACKAGE = ROOT / "JoyRM-4.pyz"


def files():
    code = dict(sources())
    code.pop("joyrm/__main__.py")
    code["__main__.py"] = b"from joyrm.rise import main\nmain()\n"
    code["joyrm/rise.py"] = Path("joyrm/rise.py").read_bytes()
    catalog = json.loads(code["joyrm/model.json"])
    catalog["reviewable"] = sorted(reviewable())
    code["joyrm/model.json"] = json.dumps(catalog, sort_keys=True).encode()
    return code


def verify(path):
    expected = files()
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(expected) or any(
            z.read(k) != v for k, v in expected.items()
        ):
            raise ValueError("changed standalone runtime")


def build(path=PACKAGE):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    with ZipFile(temp, "w") as z:
        for name, body in sorted(files().items()):
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, body)
    verify(temp)
    temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    print(build())
