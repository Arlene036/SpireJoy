"""Verify self-trained ancestors, paired rollouts, exported tensors and replay a local ZIP."""

import json
from pathlib import Path

import torch

import g127_play as study
from g26_eval import identity
from g54_release import archive
from g76_train import read_net
from g111_release import verify
from g122_runner import BIN
from g127_events import report as evidence
from g127_grade import fixed as held
from g127_report import result
from g127_train import MODULES, PARENT, locks
from v8_collect import digest

GUIDE = """# Scratch 127 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行，不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 307100000 --model binary
uv run --no-project python play.py Ironclad 307100000 --model practice
uv run --no-project python play.py Silent 307100000 --model parent
uv run --no-project python play.py Silent 307100000 --model legacy
uv run --no-project python play.py Silent 307100000 --model survival
uv run --no-project python play.py Silent 307100000 --model joint --trace trace.json
~~~

binary 与 practice 分别为纯胜负与两阶段的从零训练对照。parent 来自本项目的两阶段训练及后续自对局。legacy 为 Scratch 126 的联合模型。survival 与 joint 从相同的 parent 出发，在抓牌处比较所有选项的后续结果，前者用战斗胜负和推进，后者还看实际联动。两组战斗与其他构筑动作的训练目标相同。complete_j 是整局实战规则均分。仅供离线研究。
"""


def load(tag):
    return json.loads(result(tag).read_text())


def check_weights():
    log = load("-training")
    if log["inputs"] != locks():
        raise ValueError("changed inputs")
    lineage = json.loads(Path("results/graph124-lineage.json").read_text())
    for k in study.REF:
        if identity(study.folder(study.ARMS[k])) != lineage[k]["final"]:
            raise ValueError("control drift")
    legacy = json.loads(Path("results/graph126-training.json").read_text())[
        "artifacts"
    ]["joint"]
    if identity(study.folder(study.ARMS["legacy"])) != legacy["weights"]:
        raise ValueError("legacy drift")
    base = read_net(PARENT)
    for k, item in log["artifacts"].items():
        dest = study.folder(study.ARMS[k])
        net = read_net(dest)
        if (
            digest(dest / "scratch.pt") != item["tensor"]
            or identity(dest) != item["weights"]
        ):
            raise ValueError("changed model")
        changed = {name: 0 for name in MODULES}
        for n, y in net.state_dict().items():
            if not torch.equal(y, base.state_dict()[n]):
                (scope,) = [
                    key for key, prefix in MODULES.items() if n.startswith(prefix)
                ]
                changed[scope] += 1
        if changed != item["changed"] or not all(changed.values()):
            raise ValueError("wrong training scope")


def main():
    torch.set_num_threads(1)
    check_weights()
    r = load("")
    verify(r["code"])
    verify(r["analyses"])
    verify(load("-graph")["files"])
    verify(load("-signal")["source"])
    verify(load("-transfer")["source"])
    if load("-transfer")["weights"] != load("-held")["models"]:
        raise ValueError("different transfer actors")
    verify(load("-examples")["source"])
    verify(load("-recheck")["source"])
    if any(r["locks"][k] != v for k, v in load("-recheck")["policies"].items()):
        raise ValueError("different repeat actors")
    opportunities = load("-opportunity")
    verify(opportunities["code"])
    if any(
        opportunities[k]["records"] != r["files"][k]
        for k in ("parent", "legacy", *study.NEW)
    ):
        raise ValueError("changed opportunity sample")
    verify(load("-audit")["dependencies"])
    for tag, code in r["tables"].items():
        if digest(result("-" + tag.removesuffix("_table"))) != code:
            raise ValueError(tag)
    if held() != load("-held") or evidence() != load("-events"):
        raise ValueError("unmatched diagnostic")
    archive(
        study=study,
        version=127,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "joyrm/post127.py",
            "joyrm/frontier126.py",
            "joyrm/sequence125.py",
            "joyrm/streak124.py",
            *[
                result("-" + k)
                for k in (
                    "training",
                    "held",
                    "graph",
                    "events",
                    "signal",
                    "transfer",
                    "recheck",
                    "examples",
                    "opportunity",
                )
            ],
        ],
    )


if __name__ == "__main__":
    main()
