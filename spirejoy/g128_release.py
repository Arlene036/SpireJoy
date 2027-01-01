"""Verify self-trained ancestors, paired rollouts, exported tensors and replay a local ZIP."""

import json
from pathlib import Path

import torch

import g128_play as study
from g26_eval import identity
from g54_release import archive
from g76_train import read_net
from g111_release import verify
from g122_runner import BIN
from g128_data import PARENT
from g128_events import report as evidence
from g128_report import result
from g128_train import PRIVATE, locks
from v8_collect import digest

GUIDE = """# Scratch 128 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行，不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 309100000 --model binary
uv run --no-project python play.py Ironclad 309100000 --model practice
uv run --no-project python play.py Silent 309100000 --model parent
uv run --no-project python play.py Silent 309100000 --model build_only
uv run --no-project python play.py Silent 309100000 --model combat_only
uv run --no-project python play.py Silent 309100000 --model survival
uv run --no-project python play.py Silent 309100000 --model joint --trace trace.json
~~~

binary 与 practice 分别为纯胜负与两阶段的从零训练对照。parent 来自本项目的两阶段训练及后续自对局。survival 和 joint 用相同的早期分叉局面训练构筑、战斗两个模块。前者只看推进与胜负，后者还看联动。build_only 和 combat_only 分别仅替换 parent 的一个模块。complete_j 是整局实战规则均分。仅供离线研究。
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
    previous = json.loads(Path("results/graph127-training.json").read_text())[
        "artifacts"
    ]["joint"]
    if (
        identity(PARENT) != previous["weights"]
        or digest(PARENT / "scratch.pt") != previous["tensor"]
    ):
        raise ValueError("parent drift")
    if set(log["artifacts"]) != set(study.NEW):
        raise ValueError("missing actor")
    primary = read_net(study.folder(study.ARMS["joint"]))
    base = read_net(PARENT)
    for k, item in log["artifacts"].items():
        dest = study.folder(study.ARMS[k])
        net = read_net(dest)
        if (
            digest(dest / "scratch.pt") != item["tensor"]
            or identity(dest) != item["weights"]
        ):
            raise ValueError("changed model")
        changed = {}
        if k.endswith("_only"):
            for tag in PRIVATE:
                src = (
                    study.folder(study.ARMS["joint"]) if k == tag + "_only" else PARENT
                )
                if identity(dest)[tag] != identity(src)[tag]:
                    raise ValueError("donor file mismatch")
            prefix = PRIVATE[k.removesuffix("_only")]
            for name, value in net.state_dict().items():
                source = primary if name.startswith(prefix) else base
                if not torch.equal(value, source.state_dict()[name]):
                    raise ValueError("tower mismatch")
        for n, y in net.state_dict().items():
            if not torch.equal(y, base.state_dict()[n]):
                (scope,) = [
                    key for key, prefix in PRIVATE.items() if n.startswith(prefix)
                ]
                changed[scope] = changed.get(scope, 0) + 1
        if changed != item["changed"] or not all(changed.values()):
            raise ValueError("wrong training scope")


def main():
    torch.set_num_threads(1)
    check_weights()
    r = load("")
    verify(r["code"])
    verify(r["analyses"])
    verify(load("-graph")["files"])
    scale = load("-scale")
    verify(scale["source"])
    if any(scale[k]["records"] != r["files"][k] for k in ("parent", *study.TRAINED)):
        raise ValueError("different rule score sample")
    verify(load("-startup")["source"])
    verify(load("-alignment")["source"])
    verify(load("-signal")["source"])
    verify(load("-cross")["source"])
    opportunities = load("-opportunity")
    verify(opportunities["code"])
    if any(
        opportunities[k]["records"] != r["files"][k] for k in ("parent", *study.NEW)
    ):
        raise ValueError("changed opportunity sample")
    verify(load("-audit")["dependencies"])
    for tag, code in r["tables"].items():
        if digest(result("-" + tag.removesuffix("_table"))) != code:
            raise ValueError(tag)
    if evidence() != load("-events"):
        raise ValueError("unmatched diagnostic")
    archive(
        study=study,
        version=128,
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
                    "alignment",
                    "startup",
                    "scale",
                    "cross",
                    "graph",
                    "events",
                    "signal",
                    "opportunity",
                )
            ],
        ],
    )


if __name__ == "__main__":
    main()
