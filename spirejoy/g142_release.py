"""Reproduce the trained weights and validate every actor in the local archive."""

import torch

import g141_release
import g142_play as play
import g142_train as fit
from g54_release import archive
from g111_release import verify
from g142_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 142 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 344100000 --model joint
uv run --no-project python play.py Ironclad 344100000 --model soft
uv run --no-project python play.py Silent 344100000 --model input
uv run --no-project python play.py Ironclad 344100000 --model fixed
~~~

默认 joint 由模型为每张候选牌估计图谱排序权重。fixed 保持单位权重，constant 只学习一个全局权重，input 仅保留图谱输入投影，bare 关闭两条图谱路径。choice 关闭战斗中后续选择的搜索偏移，soft 减半主动出牌搜索偏移。另有 binary、practice、guard 三组参考。可用 --trace 加新文件名保存轨迹。complete_j 是规则代理分。
"""


def validate():
    torch.set_num_threads(1)
    g141_release.validate()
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
        ("-noise", "source"),
        ("-sequence", "source"),
        ("-startup", "source"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    if read("-diagnostics")["actors"] != {k: play.stamp(k) for k in play.NEW}:
        raise ValueError("counterfactual actor drift")
    for study in ("-case", "-resume", "-startup"):
        for key, stamp in read(study)["actors"].items():
            if play.stamp(key) != stamp:
                raise ValueError("changed study actor")
    if read("-wins")["verified"] != data["verified_wins"]:
        raise ValueError("win evidence mismatch")
    verify(read("-training")["inputs"]["files"])
    if read("-sequence")["records"] != data["files"]:
        raise ValueError("sequence source changed")
    for k, v in read("-events")["source"].items():
        verify(v["inputs"])
        if digest(play.file(k)) != v["records"]:
            raise ValueError("event source changed")
    archive(
        study=play,
        version=142,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            *(["GRAPH142_WINS.md"] if data["verified_wins"] else []),
            "GRAPH142.md",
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
