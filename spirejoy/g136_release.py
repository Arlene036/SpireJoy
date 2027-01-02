"""Reproduce the trained weights and validate every actor in the local archive."""

import torch

import g135_release
import g136_play as play
import g136_replay as replay
import g136_train as fit
from g26_eval import identity
from g54_release import archive
from g111_release import verify
from g136_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 136 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 328100000 --model reverse
uv run --no-project python play.py Ironclad 328100000 --model shuffle
uv run --no-project python play.py Silent 328100000 --model soft
uv run --no-project python play.py Ironclad 328100000 --model local
~~~

默认 reverse。其他对照包括 binary、practice、guard、first。guard_net、reverse_net 关闭战斗试算。guard_half、reverse_half、soft_half 将试算权重减半。加 --trace 并指定新文件可保存轨迹。complete_j 是独立规则评分。
"""


def validate():
    torch.set_num_threads(1)
    g135_release.validate()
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
        ("-replay", "source"),
        ("-pressure", "source"),
        ("-confirm", "source"),
        ("-boundary", "source"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    if read("-diagnostics")["actors"] != {k: play.stamp(k) for k in play.NAMES}:
        raise ValueError("counterfactual actor drift")
    if read("-replay")["actors"] != {k: play.stamp(k) for k in replay.KEYS}:
        raise ValueError("changed late actor")
    for extension in ("-pressure", "-confirm", "-boundary"):
        audit = read(extension)
        if audit["actors"] != {k: play.stamp(k) for k in audit["actors"]}:
            raise ValueError("changed conditional policy")
    if read("-wins")["verified"] != data["verified_wins"]:
        raise ValueError("win evidence mismatch")
    verify(read("-training")["inputs"]["files"])
    for k, v in read("-events")["source"].items():
        verify(v["inputs"])
        if digest(play.file(k)) != v["records"]:
            raise ValueError("event source changed")
    archive(
        study=play,
        version=136,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            *(["GRAPH136_WINS.md"] if data["verified_wins"] else []),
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
