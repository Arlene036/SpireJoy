"""Verify all paired reports and reproduce both heroes for each offline policy."""

import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import g108_play
from g26_eval import HEROES
from g54_release import archive
from g101_runner import BIN
from g102_bank import INDEX as HOLD
from g109_bank import INDEX
from g109_eval import file, read
from g109_play import ARMS, BASE, CELLS, TEST, settings, stamp
from g109_public import reduce_cases
from v8_collect import digest

GUIDE = """# Scratch 109 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在包目录内运行。请给轨迹指定一个新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 266100000
uv run --no-project python play.py Silent 266100000 --model local --trace example.json
uv run --no-project python play.py Silent 266100000 --model binary
~~~

full 是增加动作收益修正的训练组。local 见过同一批局面和未经修正的搜索分布。control 保留基础训练。三组的 _net 后缀关闭战斗搜索。off 和 boost 在同一 full 模型上关闭或放大图谱。stock、extra、saving 分别对三组调整战斗温度和药水试算。binary 和 practice 是自训 128 批参照。

complete_j 是规则代理。仅供复核，不接入游戏。"""


def result(tag=""):
    return Path(f"results/graph109{tag}.json")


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
    if train["forks"] != digest(INDEX):
        raise ValueError("different fork bank")
    for arm in CELLS:
        a = load("-" + arm + "-receipts")
        verify(a["dependencies"])
        if (
            a["actor"] != actors[arm]
            or a["data"] != r["files"][arm]
            or a["source"] != digest(Path("g109_receipts.py"))
        ):
            raise ValueError("changed replay")
    for version, impl in [(108, g108_play.stamp), (109, stamp)]:
        case = load(f"-case{version}")
        verify(case["files"])
        saved = BASE / f"case{version}.json"
        if case != reduce_cases(json.loads(saved.read_text())) | {
            "archive": digest(saved)
        }:
            raise ValueError("different action panel")
        if case["actor"] != impl("full") or case["menu_count"] != sum(
            d["menus"] for d in case["summary"].values()
        ):
            raise ValueError("changed intervention")
    for tag in ("signal", "conflict"):
        obj = load("-" + tag)
        if (
            obj["source"] != digest(Path("g109_" + tag + ".py"))
            or obj["held"] != digest(HOLD)
            or obj["train"] != digest(INDEX)
        ):
            raise ValueError("different panel")
    if load("-signal")["actors"] != {k: actors[k] for k in ("practice", *CELLS)}:
        raise ValueError("different panel actors")
    fact = load("-factor")
    pair = ("control", "stock")
    if (
        fact["source"] != digest(Path("g109_factor.py"))
        or fact["archive"] != digest(BASE / "factor.jsonl")
        or fact["actors"] != {k: actors[k] for k in pair}
        or fact["files"] != {k: r["files"][k] for k in pair}
    ):
        raise ValueError("different factorial")
    dev = load("-dev")
    if (
        dev["source"] != digest(Path("g109_dev.py"))
        or dev["runner"] != digest(BIN)
        or dev["reference"] != g108_play.stamp("saving")
    ):
        raise ValueError("different search screen")
    wins = load("-wins")
    verify(wins["dependencies"])
    if (
        wins["source"] != digest(Path("g109_repeat.py"))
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
            "signal",
            "conflict",
            "factor",
            "dev",
            "wins",
            "case108",
            "case109",
            *(a + "-receipts" for a in CELLS),
        ]
    ]


def main():
    archive(
        SimpleNamespace(
            BASE=BASE, TEST=TEST, file=file, read=read, settings=settings, stamp=stamp
        ),
        109,
        GUIDE,
        extra=[
            *check(),
            *sorted(Path(".").glob("g109_*.py")),
            "test_graph109.py",
            "results/graph103-origin.json",
        ],
        binary=BIN,
    )
    path = BASE / "Scratch109.zip"
    with ZipFile(path) as z:
        if (
            z.testzip()
            or len(set(z.namelist())) != len(z.namelist())
            or set(json.loads(z.read("actors.json"))) != set(ARMS)
        ):
            raise ValueError("bad actor bundle")
        for p in [
            *Path("results").glob("graph109*.json"),
            *Path(".").glob("g109_*.py"),
        ]:
            if z.read(str(p)) != p.read_bytes():
                raise ValueError("file mismatch")
    print("verified", len(ARMS), digest(path))


if __name__ == "__main__":
    main()
