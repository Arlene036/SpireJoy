"""Verify all paired reports and reproduce both heroes for each offline policy."""

import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from g26_eval import HEROES
from g54_release import archive
from g101_runner import BIN
from g110_conflict import report as conflict_report
from g110_earlier import report as earlier_report
from g110_eval import file, read
from g110_hold import report as held_report
from g110_pairs import report as pair_report
from g110_play import ARMS, BASE, CELLS, TEST, settings, stamp
from g110_stages import checkpoints
from g110_stages import report as stage_report
from v8_collect import digest

GUIDE = """# Scratch 110 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在包目录内运行。请给轨迹指定一个新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 268100000
uv run --no-project python play.py Silent 268100000 --model local --trace example.json
uv run --no-project python play.py Silent 268100000 --model binary
~~~

full 优先从有重复战果差异的位置续打。local 在同一场战斗随机选位置。control 使用原有的训练局面。parent 为三组共同起点。四组的 _net 后缀关闭战斗搜索。off 和 boost 在同一 full 模型上关闭或放大图谱。stock、extra、saving 分别对 control、local、full 调整战斗温度和药水试算。binary 和 practice 是自训 128 批参照。joy64 和 win64 是前 64 批的同起点对照。

complete_j 是规则代理。仅供复核，不接入游戏。"""


def result(tag=""):
    return Path(f"results/graph110{tag}.json")


def load(tag=""):
    return json.loads(result(tag).read_text())


def verify(files):
    for path, sha in files.items():
        if digest(Path(path)) != sha:
            raise ValueError("different file " + str(path))


def check():
    r = load()
    actors = {k: stamp(k) for k in ARMS}
    if r["locks"] != actors or set(r["files"]) != set(actors):
        raise ValueError("configuration changed")
    verify(r["code"])
    verify(r["analyses"])
    for tag, key in [
        ("-audit", "audit"),
        ("-choices", "picks"),
        ("-training", "training"),
    ]:
        if r[key] != digest(result(tag)):
            raise ValueError("record hash changed")
    train = load("-training")
    if train["record"] != digest(BASE / "pilot.jsonl") or train["reference"] != digest(
        Path("results/graph109-training.json")
    ):
        raise ValueError("different fork bank")
    for arm in CELLS:
        a = load("-" + arm + "-receipts")
        verify(a["dependencies"])
        if (
            a["actor"] != actors[arm]
            or a["data"] != r["files"][arm]
            or a["source"] != digest(Path("g110_receipts.py"))
        ):
            raise ValueError("changed replay")
    if load("-earlier") != earlier_report():
        raise ValueError("different earlier encounters")
    if load("-conflict") != conflict_report():
        raise ValueError("changed conflict report")
    if load("-hold") != held_report():
        raise ValueError("changed held suffix records")
    for row in train["training"].values():
        verify(row["files"])
    if load("-pairs") != pair_report() or load("-stages") != stage_report():
        raise ValueError("changed pair or stage comparisons")
    graph = load("-graph")
    verify(graph["files"])
    for h, cards in graph["heroes"].items():
        for t, v in cards.items():
            a = load("-choices")[h]["fixed_full"]["cards"][t]
            if a["menus"] != v["menus"] or any(
                abs(v[k] / a["menus"] - a["mass"][i]) > 1e-7
                for i, k in enumerate(("without", "with_all"))
            ):
                raise ValueError("different fixed graph panel")
    repeated = load("-recheck")
    if (
        repeated["signature"]["source"] != digest(Path("g110_recheck.py"))
        or repeated["signature"]["pilot"] != train["record"]
        or repeated["archive"] != digest(BASE / "recheck.json")
    ):
        raise ValueError("changed frozen actor panel")
    wins = load("-wins")
    verify(wins["dependencies"])
    if (
        wins["source"] != digest(Path("g110_repeat.py"))
        or wins["files"] != r["files"]
        or wins["verified"] != r["verified_wins"]
        or len(wins["verified"])
        != sum(v["sums"]["won"] for h in HEROES for v in r[h]["cells"].values())
    ):
        raise ValueError("changed winning trajectory")
    return [
        result("-" + tag)
        for tag in [
            "training",
            "hold",
            "conflict",
            "earlier",
            "recheck",
            "graph",
            "stages",
            "pairs",
            "wins",
            *(a + "-receipts" for a in CELLS),
        ]
    ]


def main():
    archive(
        SimpleNamespace(
            BASE=BASE, TEST=TEST, file=file, read=read, settings=settings, stamp=stamp
        ),
        110,
        GUIDE,
        extra=[
            *check(),
            *sorted(Path(".").glob("g110_*.py")),
            "test_graph110.py",
            "results/graph103-origin.json",
        ],
        checkpoints=checkpoints(),
        binary=BIN,
    )
    path = BASE / "Scratch110.zip"
    with ZipFile(path) as z:
        if (
            z.testzip()
            or len(set(z.namelist())) != len(z.namelist())
            or set(json.loads(z.read("actors.json"))) != set(ARMS) | {"joy64", "win64"}
        ):
            raise ValueError("bad actor bundle")
        for p in [
            *Path("results").glob("graph110*.json"),
            *Path(".").glob("g110_*.py"),
        ]:
            if z.read(str(p)) != p.read_bytes():
                raise ValueError("file mismatch")
    print("verified", len(ARMS) + 2, digest(path))


if __name__ == "__main__":
    main()
