"""Check paired evidence and reproduce each offline actor after unpacking."""

import json
from pathlib import Path
from types import SimpleNamespace

from g54_release import archive
from g101_runner import BIN
from g105_bank import BASE, INDEX, TEST
from g105_eval import file
from g105_extra_eval import ARMS, CELLS, read, settings, stamp
from g105_transfer import KEYS
from v8_collect import digest

GUIDE = """# Scratch 105 · A10 离线研究包

仅供 Apple Silicon macOS 离线研究。解压后进入目录，轨迹请用新的文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 258100000
uv run --no-project python play.py Silent 258100000 --model banked --trace example.json
uv run --no-project python play.py Silent 258100000 --model binary
~~~

默认 full 由接近收尾的状态逐步向前练习，shuffled 打乱同一批练习，control 保持常规练习。banked 用 full 的安排，训练时只在终局累计已通过战斗的分数。四者的 _net 版本关闭战斗搜索。off 和 boost 只改变 full 的图谱强度。stock、saving、mix_low 分别调整 control、full、shuffled 的战斗温度和药水试算。binary 和 practice 是自训 128 批参照。所有配置的 complete_j 均为原规则平均分。仅供复现行为，未接入游戏。
"""


def check():
    def result(tag):
        return Path(f"results/graph105{tag}.json")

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
            or t["source"] != digest(Path("g105_receipts.py"))
        ):
            raise ValueError(k)
    a = json.loads(result("-audit").read_text())
    verify(a["dependencies"])
    if a["source"] != digest(Path("g105_audit.py")) or any(
        a["parity"][k]["actor"] != stamp(k) for k in ARMS
    ):
        raise ValueError("changed policy")
    t = json.loads(result("-transfer").read_text())
    if (
        t["source"] != digest(Path("g105_transfer.py"))
        or t["actors"] != {k: stamp(k) for k in KEYS}
        or t["bank"] != digest(INDEX)
        or t["rooms"] != digest(Path("g104_rooms.py"))
    ):
        raise ValueError("changed transfer probe")
    if len(r["verified_wins"]) != sum(
        item["sums"]["won"]
        for h in ("Ironclad", "Silent")
        for item in r[h]["cells"].values()
    ):
        raise ValueError("win count drift")
    return [
        result("-training"),
        result("-transfer"),
        *(result(f"-{k}-receipts") for k in CELLS),
    ]


if __name__ == "__main__":
    archive(
        SimpleNamespace(
            BASE=BASE, TEST=TEST, file=file, read=read, settings=settings, stamp=stamp
        ),
        105,
        GUIDE,
        extra=[
            *check(),
            *sorted(Path(".").glob("g105_*.py")),
            "test_graph105.py",
            "GRAPH105_ADDENDUM.md",
            "joyrm/banked105.py",
            "joyrm/paired103.py",
            "results/graph103-origin.json",
        ],
        binary=BIN,
    )
