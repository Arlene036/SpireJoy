"""Check paired evidence and reproduce each offline actor after unpacking."""

import json
from pathlib import Path
from types import SimpleNamespace

from g54_release import archive
from g106_bank import ARCHIVE, HOLD
from g106_rooms import INDEX
from g107_dev import BASE, TEST
from g107_eval import file, read
from g107_legal import OBSERVER
from g107_play import ARMS, CELLS, settings, stamp
from g107_runner import BIN
from g107_transfer import KEYS
from v8_collect import digest

GUIDE = """# Scratch 107 · A10 离线研究包

仅供 Apple Silicon macOS 离线研究。解压后进入目录，轨迹请用新的文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 262100000
uv run --no-project python play.py Silent 262100000 --model local --trace example.json
uv run --no-project python play.py Silent 262100000 --model binary
~~~

默认 full 为四条路线延后六回合筛选，local 延后三回合，control 沿用旧搜索。front 是旧权重配长搜索，back 是新权重配旧搜索。三组的 _net 版本关闭战斗搜索。off 和 boost 改变 full 的图谱强度。stock、extra、saving 分别调整 control、local、full 的战斗温度和药水试算。binary 和 practice 是自训 128 批参照。所有配置的 complete_j 均为原规则平均分。仅供复现行为，未接入游戏。"""


def check():
    def result(tag):
        return Path(f"results/graph107{tag}.json")

    def verify(deps):
        for p, v in deps.items():
            if digest(Path(p)) != v:
                raise ValueError(f"changed evidence in {p}")

    r = json.loads(result("").read_text())
    if set(r["locks"]) != set(ARMS) or set(r["files"]) != set(ARMS):
        raise ValueError("actor coverage")
    verify(r["code"])
    verify(r["analyses"])
    for tag, key in (
        ("-choices", "picks"),
        ("-audit", "audit"),
        ("-training", "training"),
    ):
        if digest(result(tag)) != r[key]:
            raise ValueError(key)
    for k in CELLS:
        t = json.loads(result(f"-{k}-receipts").read_text())
        verify(t["dependencies"])
        if (
            t["actor"] != stamp(k)
            or t["data"] != r["files"][k]
            or t["source"] != digest(Path("g107_receipts.py"))
        ):
            raise ValueError(k)
    a = json.loads(result("-audit").read_text())
    verify(a["dependencies"])
    if a["source"] != digest(Path("g107_audit.py")) or any(
        a["parity"][k]["actor"] != stamp(k) for k in ARMS
    ):
        raise ValueError("changed policy")
    t = json.loads(result("-transfer").read_text())
    if (
        t["source"] != digest(Path("g107_transfer.py"))
        or t["actors"] != {k: stamp(k) for k in KEYS}
        or t["bank"] != digest(INDEX)
        or t["rooms"] != digest(Path("g104_rooms.py"))
    ):
        raise ValueError("changed transfer probe")
    training = json.loads(result("-training").read_text())
    held = json.loads(result("-fidelity").read_text())
    if (
        training["archive"] != digest(ARCHIVE)
        or training["held"] != digest(HOLD)
        or held["archive"] != training["held"]
        or held["source"] != digest(Path("g107_fidelity.py"))
        or held["reader"] != digest(Path("g106_train.py"))
        or held["actors"] != {k: stamp(k) for k in ("practice", *CELLS)}
    ):
        raise ValueError("changed replay evidence")
    point = json.loads(result("-checkpoints").read_text())
    if (
        point["source"] != digest(Path("g107_checkpoint.py"))
        or point["data"] != r["files"]["full"]
        or point["actors"] != {k: stamp(k) for k in ("full", "full_net")}
        or [(x["hero"], x["opening"]) for x in point["runs"]]
        != [(x["hero"], x["opening"]) for x in r["verified_wins"] if x["key"] == "full"]
    ):
        raise ValueError("different winner checkpoints")
    errors = json.loads(result("-errors").read_text())
    if (
        errors["source"] != digest(Path("g107_fidelity.py"))
        or errors["archive"] != digest(HOLD)
        or errors["actors"] != {k: stamp(k) for k in CELLS}
    ):
        raise ValueError("mismatched combat errors")
    for h in ("Ironclad", "Silent"):
        a, b = held[h]["all"]["kl"], errors[h]["kl"]
        if a["menus"] != b["menus"] or any(
            abs(a["means"][k] - b["means"][k]) > 1e-5 for k in CELLS
        ):
            raise ValueError("different KL populations")
    wins = json.loads(result("-wins").read_text())
    verify(wins["dependencies"])
    if (
        wins["files"] != r["files"]
        or wins["verified"] != r["verified_wins"]
        or wins["source"] != digest(Path("g107_repeat.py"))
    ):
        raise ValueError("different winners")
    if len(r["verified_wins"]) != sum(
        item["sums"]["won"]
        for h in ("Ironclad", "Silent")
        for item in r[h]["cells"].values()
    ):
        raise ValueError("win count drift")
    follow = json.loads(result("-follow").read_text())
    setup = json.loads(result("-setup").read_text())
    dev = json.loads(result("-dev").read_text())
    if (
        setup["source"] != digest(Path("g107_setup.py"))
        or setup["tools"] != digest(BIN)
        or setup["instrumentation"] != digest(Path("g107_legal.py"))
        or setup["observer"] != digest(OBSERVER)
        or setup["roles"] != digest(Path("knowledge/graph.json"))
        or follow["prior"] != digest(result("-setup"))
        or follow["source"] != digest(Path("g107_follow.py"))
        or len(follow["samples"]) != 2
        or setup["fields"] != follow["fields"]
        or dev["source"] != digest(Path("g107_dev.py"))
        or dev["runner"] != digest(BIN)
    ):
        raise ValueError("changed search diagnostics")
    return [
        result("-setup"),
        result("-follow"),
        result("-dev"),
        result("-training"),
        result("-transfer"),
        result("-fidelity"),
        result("-errors"),
        result("-checkpoints"),
        result("-wins"),
        *(result(f"-{k}-receipts") for k in CELLS),
    ]


if __name__ == "__main__":
    archive(
        SimpleNamespace(
            BASE=BASE, TEST=TEST, file=file, read=read, settings=settings, stamp=stamp
        ),
        107,
        GUIDE,
        extra=[
            *check(),
            *sorted(Path(".").glob("g107_*.py")),
            "test_graph107.py",
            "g105_signal.py",
            "results/graph103-origin.json",
        ],
        binary=BIN,
    )
