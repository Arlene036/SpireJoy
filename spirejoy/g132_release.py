"""Reproduce the trained weights and validate every actor in the local archive."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import g131_release
import g132_play as play
import g132_train as fit
from g26_eval import identity
from g54_release import archive
from g76_train import read_net
from g111_release import verify
from g132_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 132 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 316100000 --model binary
uv run --no-project python play.py Ironclad 316100000 --model practice
uv run --no-project python play.py Silent 316100000 --model parent
uv run --no-project python play.py Silent 316100000 --model branch
uv run --no-project python play.py Silent 316100000 --model replay
uv run --no-project python play.py Silent 316100000 --model aligned
uv run --no-project python play.py Silent 316100000 --model fixed
uv run --no-project python play.py Silent 316100000 --model mixed
uv run --no-project python play.py Silent 316100000 --model aligned_net
~~~

可加 --trace 并指定新文件名保存轨迹。parent、mixed、branch、replay、aligned 均有 _net 版本，关闭战斗搜索，仍使用构筑图谱与导航。complete_j 只代表规则分。结论见 README.md。
"""


def validate():
    torch.set_num_threads(1)
    g131_release.validate()
    trained = read("-training")
    if trained["inputs"] != fit.inputs():
        raise ValueError("changed sources")
    for k, v in trained["artifacts"].items():
        folder = play.folder(play.ARMS[k])
        if (
            identity(folder) != v["weights"]
            or digest(folder / "scratch.pt") != v["tensor"]
        ):
            raise ValueError("changed weights")
    return trained


def reproduce():
    """Only read the existing models during parallel evaluation."""
    expected = validate()

    def check(net, folder):
        saved = read_net(folder)
        if any(
            not torch.equal(w, saved.state_dict()[n])
            for n, w in net.state_dict().items()
        ):
            raise ValueError("changed tensors")

    with (
        patch.object(fit, "checkpoint", check),
        TemporaryDirectory() as tmp,
        patch.object(fit, "OUT", Path(tmp) / "replica.json"),
    ):
        fit.train()
        if json.loads(fit.OUT.read_text()) != expected:
            raise ValueError("training record changed")
    print("all parameters and batch logs reproduced")


def main():
    validate()
    data = read("")
    verify(data["code"])
    verify(data["analysis"])
    for tag, sha in data["tables"].items():
        name = "choices" if tag == "choices_table" else tag
        if digest(file("-" + name)) != sha:
            raise ValueError("table drift")
    for tag, field in (
        ("-graph", "files"),
        ("-diagnostics", "source"),
        ("-engine", "source"),
        ("-wins", "dependencies"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    gain = read("-gain")
    verify(gain["source"]["files"])
    if gain["entry_digest"] != digest(file("-entry")):
        raise ValueError("wrong gain controls")
    entry = read("-entry")["source"]
    verify(entry["files"])
    if any(play.stamp(k) != v for k, v in entry["actors"].items()):
        raise ValueError("conditional replay drift")
    for k, v in read("-events")["source"].items():
        verify(v["inputs"])
        if digest(play.file(k)) != v["records"]:
            raise ValueError("event source changed")
    archive(
        study=play,
        version=132,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            "GRAPH132_WINS.md",
            "joyrm/post127.py",
            "joyrm/sequence125.py",
            *[
                file("-" + tag)
                for tag in data["tables"]
                if tag not in ("usage", "audit", "choices_table")
            ],
        ],
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["reproduce"]:
        reproduce()
    else:
        main()
