"""Fail closed on stale analyses and verify both heroes from the extracted archive."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import g115_eval as suite
from g26_eval import HEROES
from g54_release import archive
from g101_runner import BIN
from g111_release import verify
from g115_activation import FIELDS, N, summarize
from g115_consistency import report as consistency
from g115_context import report as context
from g115_decisions import report as decisions
from g115_panel import report
from g115_proof import comparison
from g115_stages import checkpoints
from g115_stages import report as stages
from g115_start import audit
from g115_transfer import REPS, STREAM, summary
from g115_transfer import report as transfer
from g115_winlog import markdown
from v8_collect import digest

GUIDE = """# Scratch 115 · 离线研究包

适用于 Apple Silicon macOS。解压后在目录内运行。记录轨迹时请指定新的文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 278100000 --model binary
uv run --no-project python play.py Silent 278100000 --model practice
uv run --no-project python play.py Silent 278100000 --model bridge
uv run --no-project python play.py Silent 278100000 --model control
uv run --no-project python play.py Ironclad 278100000 --model local
uv run --no-project python play.py Silent 278100000 --model full --trace example.json
~~~

win64 与 joy64 来自随机起点，前 64 批分别用通关与爽感。binary、practice 为第 128 批纯胜负和两阶段策略。bridge 前 64 批只奖励通关，后 64 批采用与 practice 相同的混合训练。parent 是三组共同的第 152 批起点。control 为 Mean。local 为 Focus。full 为 Late。后三者均为第 176 批。_net 后缀关闭战斗搜索。off 和 boost 在 full 上关闭或放大图谱。save_focus、saving 分别对 local、full 调整战斗温度和药水试算。

模型仅供研究。complete_j 是规则评分，不能当作真人判断。不会替换游戏助手。
"""


def result(tag=""):
    return Path(f"results/graph115{tag}.json")


def load(tag=""):
    return json.loads(result(tag).read_text())


def check():
    r = load()
    actors = {k: suite.stamp(k) for k in suite.ARMS}
    if r["locks"] != actors or set(r["files"]) != set(actors):
        raise ValueError("changed actors")
    for key in ("code", "analyses"):
        verify(r[key])
    for tag, key in [
        ("-audit", "audit"),
        ("-training", "training"),
        ("-choices", "picks"),
    ]:
        if digest(result(tag)) != r[key]:
            raise ValueError("stale analysis")
    for k in suite.CELLS:
        a = load(f"-{k}-receipts")
        verify(a["dependencies"])
        if (
            a["actor"] != actors[k]
            or a["data"] != r["files"][k]
            or a["source"] != digest(Path("g111_receipts.py"))
        ):
            raise ValueError("changed natural replay")
    train = load("-training")
    for u in train["training"].values():
        verify(u["files"])
    if train["reference"] != digest(Path("results/graph111-training.json")):
        raise ValueError("wrong source")
    if load("-entries") != report() or load("-stages") != stages():
        raise ValueError("changed comparisons")
    t = load("-transfer")
    if (
        train["mixed"] != digest(result("-start"))
        or train["matched"] != comparison()
        or load("-start") != audit()
        or t != transfer()
        or t["networks"] != {k: actors[k]["source"] for k in suite.CELLS}
    ):
        raise ValueError("changed training or transfer")
    activation = load("-activation")
    if context() != load("-context"):
        raise ValueError("unmatched support contexts")
    if activation["reps"] != N or activation["fields"] != list(FIELDS):
        raise ValueError("changed timing study")
    q = load("-opportunities")
    if q["graph"] != digest(Path("knowledge/graph.json")):
        raise ValueError("inconsistent graph")
    if (
        q["wrapper"] != digest(Path("g115_opportunities.py"))
        or q["source"] != digest(Path("g112_opportunities.py"))
        or q["reader"] != digest(Path("g91_receipts.py"))
    ):
        raise ValueError("changed diagnostic")
    for k in suite.CELLS:
        measured = load(f"-{k}-receipts")
        for h in HEROES:
            c = r[h]["cells"][k]
            if (
                abs(measured["quality"][h]["mean_j"] / c["n"] - c["rate"]["complete_j"])
                > 1e-7
            ):
                raise ValueError("mismatched terminal score")
        data = activation["actors"][k]
        if (
            data["code"] != digest(Path("g115_activation.py"))
            or data["data"] != r["files"][k]
            or data["weights"] != actors[k]["source"]
        ):
            raise ValueError("changed timing inputs")
        for card, v in q["actors"][k]["counts"].items():
            rows = [a for a in data["rows"] if a["card"] == card]
            if (
                len(rows) != v["playable"]
                or len({a["opening"] for a in rows}) != len(rows)
                or sum(a["played"] for a in rows) != v["first_play"]
                or summarize(rows) != data["summary"][card]
            ):
                raise ValueError("incomplete timing study")
        receipts = measured["heroes"]["Silent"]
        if q["actors"][k]["data"] != r["files"][k] or any(
            a["runs"] != receipts[t]["runs"] or a["played"] != receipts[t]["used"]
            for t, a in q["actors"][k]["counts"].items()
        ):
            raise ValueError("unmatched usage")
    if decisions() != load("-decisions") or consistency() != load("-consistency"):
        raise ValueError("changed draft forks")
    recheck = load("-recheck")
    if (
        recheck["source"] != digest(result("-transfer"))
        or recheck["actors"] != {k: actors[k]["source"] for k in ("local", "full")}
        or recheck["stream"] != STREAM
        or recheck["repeats"] != REPS
    ):
        raise ValueError("changed recheck inputs")
    for h in HEROES:
        rows = []
        for hero, seed, index, a, b, data in recheck["data"]:
            if hero != h:
                continue
            v = np.asarray(data)
            if a == b or v.shape != (REPS, 2, 2) or not ((0 <= v) & (v <= 1)).all():
                raise ValueError("invalid switched pair")
            rows.append((h, seed, index, v, 0, 1))
        count = t["hold"][h]["counts"]["raw_switches"]
        if len({r[:3] for r in rows}) != count or len(rows) != count:
            raise ValueError("missing action switch")
        stats = summary(rows)
        expected = recheck["heroes"][h]
        if stats != dict(expected, branches=stats["branches"]):
            raise ValueError("changed recheck results")
    graph = load("-graph")
    verify(graph["files"])
    choices = load("-choices")
    for h, cards in graph["heroes"].items():
        for card, v in cards.items():
            a = choices[h]["fixed_full"]["cards"][card]
            if a["menus"] != v["menus"] or any(
                abs(v[k] / a["menus"] - a["mass"][i]) > 1e-7
                for i, k in enumerate(("without", "with_all"))
            ):
                raise ValueError("different graph decomposition")
    wins = load("-wins")
    verify(wins["dependencies"])
    if (
        wins["source"] != digest(Path("g115_repeat.py"))
        or wins["files"] != r["files"]
        or wins["verified"] != r["verified_wins"]
        or len(wins["verified"])
        != sum(v["sums"]["won"] for h in HEROES for v in r[h]["cells"].values())
    ):
        raise ValueError("inconsistent winners")


def main():
    check()
    if Path("GRAPH115_WINS.md").read_text() != markdown():
        raise ValueError("changed victory log")
    files = [
        *sorted(Path("results").glob("graph115*.json")),
        *sorted(Path(".").glob("g115_*.py")),
    ]
    defaults = {result(t) for t in ("", "-audit", "-usage", "-choices")}
    archive(
        suite,
        115,
        GUIDE,
        extra=[
            *(p for p in files if p not in defaults),
            "test_graph115.py",
            "GRAPH115_WINS.md",
            "joyrm/earned111.py",
            "joyrm/late115.py",
            "results/graph103-origin.json",
        ],
        checkpoints=checkpoints(),
        binary=BIN,
    )
    package = suite.BASE / "Scratch115.zip"
    with ZipFile(package) as z:
        if (
            z.testzip()
            or len(set(z.namelist())) != len(z.namelist())
            or set(json.loads(z.read("actors.json")))
            != set(suite.ARMS) | {"joy64", "win64"}
            or any(z.read(str(p)) != p.read_bytes() for p in files)
        ):
            raise ValueError("bad package")
    print("Verified", len(suite.ARMS) + 2, "actors", digest(package))


if __name__ == "__main__":
    main()
