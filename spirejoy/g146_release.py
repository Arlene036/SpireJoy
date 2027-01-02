"""Reproduce the trained weights and validate every actor in the local archive."""

import torch

import g145_release
import g146_play as play
import g146_train as fit
from g54_release import archive
from g111_release import verify
from g146_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 146 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 356100000 --model joint
uv run --no-project python play.py Ironclad 356100000 --model cover
uv run --no-project python play.py Silent 356100000 --model parent
uv run --no-project python play.py Ironclad 356100000 --model bare
~~~

joint 补齐训练局面，并提高有两组分叉证据的菜单在主损失中的相对权重。parent 复现上一版，cover 只补齐采样，weight 只调整损失权重。input 在推理时保留图谱投影，关闭排序偏移。bare 同时关闭两条路径。binary 与 practice 是早期参考。可用 --trace 加新文件名保存回放。complete_j 是整局规则代理分。\n"""


def validate():
    torch.set_num_threads(1)
    g145_release.validate()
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
        ("-flow", "source"),
        ("-swap", "source"),
        ("-tail", "source"),
        ("-sequence", "source"),
        ("-startup", "source"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    if read("-diagnostics")["actors"] != {k: play.stamp(k) for k in play.NEW}:
        raise ValueError("counterfactual actor drift")
    for study in (
        "-case",
        "-resume",
        "-startup",
        "-suffix",
        "-receipt",
        "-swap",
        "-tail",
    ):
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
        version=146,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            *(["GRAPH146_WINS.md"] if data["verified_wins"] else []),
            "GRAPH146.md",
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
