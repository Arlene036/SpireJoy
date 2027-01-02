"""Reproduce the trained weights and validate every actor in the local archive."""

import torch

import g139_release
import g140_play as play
import g140_train as fit
from g26_eval import identity
from g54_release import archive
from g111_release import verify
from g140_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 140 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 338100000 --model joint
uv run --no-project python play.py Ironclad 338100000 --model bridge
uv run --no-project python play.py Silent 338100000 --model context
uv run --no-project python play.py Ironclad 338100000 --model local
~~~

默认 joint 使用跨三场战斗与跨幕反馈，后续选牌的战斗搜索偏移缩到四分之一。local 使用单场反馈和原强度，bridge 只改变后续选牌搜索，context 只改变训练反馈。另有 binary、practice、guard。可用 --trace 加新文件名保存轨迹。complete_j 是独立规则评分。
"""


def validate():
    torch.set_num_threads(1)
    g139_release.validate()
    trained = read("-training")
    if trained["inputs"] != fit.origin():
        raise ValueError("changed sources")
    for k, v in trained["artifacts"].items():
        folder = play.folder(play.ARMS[k])
        if (
            identity(folder) != v["weights"]
            or digest(folder / "scratch.pt") != v["tensor"]
        ):
            raise ValueError("changed weights")
    return trained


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
        ("-natural", "source"),
        ("-resume", "source"),
        ("-case", "source"),
        ("-startup", "source"),
        ("-delay", "source"),
        ("-strength", "source"),
        ("-diagnostics-panel", "source"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    if read("-diagnostics")["actors"] != {k: play.stamp(k) for k in play.NAMES}:
        raise ValueError("counterfactual actor drift")
    for study in ("-case", "-resume", "-strength", "-startup", "-delay"):
        for key, stamp in read(study)["actors"].items():
            if play.stamp(key) != stamp:
                raise ValueError("changed study actor")
    if read("-wins")["verified"] != data["verified_wins"]:
        raise ValueError("win evidence mismatch")
    verify(read("-training")["inputs"]["files"])
    for k, v in read("-events")["source"].items():
        verify(v["inputs"])
        if digest(play.file(k)) != v["records"]:
            raise ValueError("event source changed")
    archive(
        study=play,
        version=140,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            *(["GRAPH140_WINS.md"] if data["verified_wins"] else []),
            "GRAPH140.md",
            "joyrm/reuse140.py",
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
    main()
