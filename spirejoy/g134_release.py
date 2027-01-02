"""Reproduce the trained weights and validate every actor in the local archive."""

import torch

import g133_release
import g134_play as play
import g134_train as fit
from g26_eval import identity
from g54_release import archive
from g111_release import verify
from g134_report import file, read
from v8_collect import digest

GUIDE = """# Scratch 134 · 离线研究包

适合 Apple Silicon macOS。在解压目录中运行。不会读写游戏助手。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 321100000 --model binary
uv run --no-project python play.py Ironclad 321100000 --model practice
uv run --no-project python play.py Silent 321100000 --model guard
uv run --no-project python play.py Silent 321100000 --model solo
uv run --no-project python play.py Silent 321100000 --model split
uv run --no-project python play.py Silent 321100000 --model chain
uv run --no-project python play.py Silent 321100000 --model pulse
uv run --no-project python play.py Silent 321100000 --model guard_net
uv run --no-project python play.py Silent 321100000 --model chain_net
~~~

可加 --trace 并指定新文件名保存轨迹。guard_net 和 chain_net 只关闭战斗搜索，仍使用构筑图谱与导航。默认运行 chain。complete_j 只代表规则分。结论见 README.md。
"""


def validate():
    torch.set_num_threads(1)
    g133_release.validate()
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
        ("-reach", "source"),
        ("-wins", "dependencies"),
        ("-opportunity", "code"),
        ("-audit", "dependencies"),
    ):
        verify(read(tag)[field])
    if read("-diagnostics")["actors"] != {k: play.stamp(k) for k in play.NAMES}:
        raise ValueError("counterfactual actor drift")
    verify(read("-training")["inputs"]["files"])
    for k, v in read("-events")["source"].items():
        verify(v["inputs"])
        if digest(play.file(k)) != v["records"]:
            raise ValueError("event source changed")
    archive(
        study=play,
        version=134,
        guide=GUIDE,
        primary=data["primary"],
        binary=play.BIN,
        extra=[
            *(["GRAPH134_WINS.md"] if data["verified_wins"] else []),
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
