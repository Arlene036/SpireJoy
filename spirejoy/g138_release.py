"""Reproduce the trained weights and validate every actor in the local archive."""

import torch

import g137_release
import g138_play as play
import g138_train as fit
from g26_eval import identity
from g54_release import archive
from g111_release import verify
from g138_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 138 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 333100000 --model joint
uv run --no-project python play.py Ironclad 333100000 --model bridge
uv run --no-project python play.py Silent 333100000 --model context
uv run --no-project python play.py Ironclad 333100000 --model local
~~~

默认 joint。其他对照包括 binary、practice、guard。mute 关闭 joint 额外的图谱输入，louder 将其放大四倍，两者均保留固定的图谱重排。加 --trace 并指定新文件可保存轨迹。complete_j 是独立规则评分。
"""


def validate():
    torch.set_num_threads(1)
    g137_release.validate()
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
        ("-startup", "source"),
        ("-wins", "dependencies"),
        ("-natural", "source"),
        ("-pressure", "source"),
        ("-center", "source"),
        ("-follow", "source"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    if read("-diagnostics")["actors"] != {k: play.stamp(k) for k in play.NAMES}:
        raise ValueError("counterfactual actor drift")
    for key, sha in read("-training")["artifacts"]["joint"]["probes"].items():
        if digest(play.folder(play.ARMS[key]) / (key + ".json")) != sha:
            raise ValueError("changed graph treatment")
    for key, stamp in read("-follow")["actors"].items():
        if play.stamp(key) != stamp:
            raise ValueError("changed case actor")
    if read("-wins")["verified"] != data["verified_wins"]:
        raise ValueError("win evidence mismatch")
    verify(read("-training")["inputs"]["files"])
    for k, v in read("-events")["source"].items():
        verify(v["inputs"])
        if digest(play.file(k)) != v["records"]:
            raise ValueError("event source changed")
    archive(
        study=play,
        version=138,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            *(["GRAPH138_WINS.md"] if data["verified_wins"] else []),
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
