"""Reproduce the trained weights and validate every actor in the local archive."""

import torch

import g140_release
import g141_play as play
import g141_train as fit
from g26_eval import identity
from g54_release import archive
from g111_release import verify
from g141_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 141 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 341100000 --model joint
uv run --no-project python play.py Ironclad 341100000 --model combat
uv run --no-project python play.py Silent 341100000 --model build
uv run --no-project python play.py Ironclad 341100000 --model control
~~~

默认 joint 对构筑和战斗都加入同状态分叉的排序损失。control 保持原损失，build 和 combat 分别只替换构筑和战斗塔。四组后续选牌的战斗搜索偏移都为四分之一。另有 binary、practice、guard。可用 --trace 加新文件名保存轨迹。complete_j 是独立规则评分。
"""


def validate():
    torch.set_num_threads(1)
    g140_release.validate()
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
        ("-recheck", "source"),
        ("-graphcheck", "source"),
        ("-engine", "source"),
        ("-wins", "dependencies"),
        ("-natural", "source"),
        ("-resume", "source"),
        ("-case", "source"),
        ("-startup", "source"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    if read("-diagnostics")["actors"] != {k: play.stamp(k) for k in play.NAMES}:
        raise ValueError("counterfactual actor drift")
    for study in ("-case", "-resume", "-startup", "-recheck", "-graphcheck"):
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
        version=141,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            *(["GRAPH141_WINS.md"] if data["verified_wins"] else []),
            "GRAPH141.md",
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
