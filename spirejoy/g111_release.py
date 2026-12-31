"""Verify all paired reports and reproduce both heroes for each offline policy."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import g111_blend
from g26_eval import HEROES, encode
from g54_release import archive
from g101_runner import BIN
from g111_blend import report as blend_report
from g111_coverage import report as coverage_report
from g111_eval import file, read
from g111_handoff import report as handoff_report
from g111_hold import report as held_report
from g111_mixeval import checkpoint as extra_checkpoint
from g111_mixeval import report as rescue_report
from g111_play import ARMS, BASE, CELLS, TEST, settings, stamp
from g111_stages import checkpoints
from g111_stages import report as stage_report
from g111_witness import report as witness_report
from v8_collect import digest

GUIDE = """# Scratch 111 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在包目录内运行。请给轨迹指定一个新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 270100000
uv run --no-project python play.py Silent 270100000 --model local --trace example.json
uv run --no-project python play.py Silent 270100000 --model binary
uv run --no-project python play.py Silent 270100000 --model blend
~~~

full 使用后期训练起点和分幕累计终局奖励。local 使用相同起点和原有战斗均分。control 使用原有的训练局面。parent 为三组共同起点。四组的 _net 后缀关闭战斗搜索。off 和 boost 在同一 full 模型上关闭或放大图谱。stock、extra、saving 分别对 control、local、full 调整战斗温度和药水试算。binary 和 practice 是自训 128 批参照。joy64 和 win64 是前 64 批的同起点对照。

blend 是补充训练的混合奖励实验。complete_j 是规则代理。仅供复核，不接入游戏。"""


def result(tag=""):
    return Path(f"results/graph111{tag}.json")


def load(tag=""):
    return json.loads(result(tag).read_text())


def verify(files):
    for path, sha in files.items():
        if digest(Path(path)) != sha:
            raise ValueError("different file " + str(path))


def verify_continuations():
    """Verify the original private digest before publishing relative paths."""
    source = held_report()
    private = encode(source) + "\n"
    for entry in source.values():
        files = entry["inputs"]["sources"]
        path = str(Path("g111_hold.py").resolve())
        files["g111_hold.py"] = files.pop(path)
    public = encode(source) + "\n"
    target = result("-hold")
    if target.read_text() not in (private, public):
        raise ValueError("changed held suffix records")
    # Training binds the raw holdout manifest, including its local source path.
    # Reconstruct that manifest without writing it into the public archive.
    with TemporaryDirectory() as tmp:
        ref = Path(tmp) / "hold.json"
        ref.write_text(private)
        with patch.object(g111_blend, "RESULT", ref):
            if load("-blend") != blend_report():
                raise ValueError("unverified mixture")
    if target.read_text() != public:
        target.write_text(public)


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
    if train["record"] != digest(BASE / "frontier/index.json") or train[
        "reference"
    ] != digest(Path("results/graph110-training.json")):
        raise ValueError("different fork bank")
    for arm in CELLS:
        a = load("-" + arm + "-receipts")
        verify(a["dependencies"])
        if (
            a["actor"] != actors[arm]
            or a["data"] != r["files"][arm]
            or a["source"] != digest(Path("g111_receipts.py"))
        ):
            raise ValueError("changed replay")
    if load("-witness") != witness_report():
        raise ValueError("unverified search result")
    if load("-handoff") != handoff_report():
        raise ValueError("unverified handoff")
    # JSON object keys for the numeric audit steps are strings on disk.
    if result("-rescue").read_text() != encode(rescue_report()) + "\n":
        raise ValueError("unverified exploratory fit")
    if load("-coverage") != coverage_report():
        raise ValueError("unverified graph coverage")
    verify_continuations()
    for row in train["training"].values():
        verify(row["files"])
    if load("-stages") != stage_report():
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
    wins = load("-wins")
    verify(wins["dependencies"])
    if (
        wins["source"] != digest(Path("g111_repeat.py"))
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
            "witness",
            "handoff",
            "blend",
            "coverage",
            "rescue",
            "graph",
            "stages",
            "wins",
            *(a + "-receipts" for a in CELLS),
        ]
    ]


def main():
    archive(
        SimpleNamespace(
            BASE=BASE, TEST=TEST, file=file, read=read, settings=settings, stamp=stamp
        ),
        111,
        GUIDE,
        extra=[
            *check(),
            *sorted(Path(".").glob("g111_*.py")),
            "test_graph111.py",
            "joyrm/earned111.py",
            "results/graph103-origin.json",
        ],
        checkpoints=checkpoints() | extra_checkpoint(),
        binary=BIN,
    )
    path = BASE / "Scratch111.zip"
    with ZipFile(path) as z:
        if (
            z.testzip()
            or len(set(z.namelist())) != len(z.namelist())
            or set(json.loads(z.read("actors.json")))
            != set(ARMS) | {"joy64", "win64", "blend"}
        ):
            raise ValueError("bad actor bundle")
        for p in [
            *Path("results").glob("graph111*.json"),
            *Path(".").glob("g111_*.py"),
        ]:
            if z.read(str(p)) != p.read_bytes():
                raise ValueError("file mismatch")
    print("verified", len(ARMS) + 3, digest(path))


if __name__ == "__main__":
    main()
