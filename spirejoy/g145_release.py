"""Reproduce the trained weights and validate every actor in the local archive."""

import torch

import g144_release
import g145_play as play
import g145_train as fit
from g54_release import archive
from g111_release import verify
from g145_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 145 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 353100000 --model joint
uv run --no-project python play.py Ironclad 353100000 --model half
uv run --no-project python play.py Silent 353100000 --model parent
uv run --no-project python play.py Ironclad 353100000 --model zero
~~~

joint 为战斗塔独立拟合后加完整搜索，parent 使用相同开局复现上一版。zero、half、high 将 joint 的搜索权重改为零、一半、一点五倍。oldzero、oldhalf、oldhigh 对 parent 作相同调整。binary、practice 为早期参考。可用 --trace 加新文件名保存轨迹。complete_j 为规则代理分。
"""


def validate():
    torch.set_num_threads(1)
    g144_release.validate()
    trained = read("-training")
    if trained["inputs"] != fit.origin():
        raise ValueError("changed sources")
    if trained["actors"] != {k: play.stamp(k) for k in play.NEW}:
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
        ("-transfer", "source"),
        ("-receipt", "source"),
        ("-energy", "source"),
        ("-suffix", "source"),
        ("-mix", "source"),
        ("-pressure", "source"),
        ("-coverage", "source"),
        ("-sequence", "source"),
        ("-startup", "source"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    if read("-diagnostics")["actors"] != {k: play.stamp(k) for k in play.NEW}:
        raise ValueError("counterfactual actor drift")
    for study in ("-case", "-resume", "-startup", "-suffix", "-receipt"):
        for key, stamp in read(study)["actors"].items():
            if play.stamp(key) != stamp:
                raise ValueError("changed study actor")
    if read("-wins")["verified"] != data["verified_wins"]:
        raise ValueError("win evidence mismatch")
    verify(read("-training")["inputs"])
    if read("-sequence")["records"] != data["files"]:
        raise ValueError("sequence source changed")
    for k, v in read("-events")["source"].items():
        verify(v["inputs"])
        if digest(play.file(k)) != v["records"]:
            raise ValueError("event source changed")
    archive(
        study=play,
        version=145,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            *(["GRAPH145_WINS.md"] if data["verified_wins"] else []),
            "GRAPH145.md",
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
