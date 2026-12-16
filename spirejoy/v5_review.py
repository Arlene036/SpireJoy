"""Local diagnostic viewer with actual reward decisions, distinct from blind review."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from metrics import measure
from v2_blind import deck, info, name
from v2_env import ROLES, load
from v2_signal import clean
from v4_audit import options
from v4_data import TEST
from v5_audit import supply
from v5_eval import ROOT
from v5_fork_probe import realization
from v5_report import CARDS


def display(p, i):
    k = p["kinds"][i]
    if k == 18:
        return "跳过"
    if k != 17:
        return "其他操作"
    t = next(t for t in p["tokens"] if t[0] == p["indices"][i])
    return name(options(p)[i]) + ("+" if t[3] == 1 else "")


def case(d, j, idx):
    p = d["path"][j]
    a = p["selected"]
    key = clean(options(p)[idx])
    current = info(p)
    tail = d["trace"][p["seen"] :]
    plays = [r for r in tail if r[6] == "play" and r[4] and clean(r[4]) == key]
    return dict(
        current,
        act=p["act"],
        floor=p["floor"],
        size=len(p["deck"]),
        picked=a == idx,
        alternatives=[display(p, i) for i in range(len(p["kinds"]))],
        chosen=a,
        teacher=p["teacher"],
        next=[
            (q["floor"], display(q, q["selected"]))
            for q in d["path"][j + 1 :]
            if q["type"] == 10
        ],
        end=d["floor"],
        won=d["outcome"] == "won",
        hands=len({(r[0], r[2]) for r in tail if any(clean(k) == key for k in r[9])}),
        plays=len(plays),
        boss_plays=sum(r[1] == "boss" for r in plays),
        final=deck(d["deck"]),
        tags=measure(dict(d, char=d["role"]))["tags"],
    )


@torch.inference_mode()
def score_parts(d, j, model):
    from v4_train import sample

    p = d["path"][j]
    item = sample(d, j)
    if hasattr(model, "planner"):
        score, _, _, ref, _, own, gain, pred = model.parts(item)
        torch.testing.assert_close(score, torch.tensor(p["new"]), atol=1e-6, rtol=1e-5)
        if int(score.argmax()) != p["selected"]:
            raise ValueError("Displayed action mismatch")
        return {
            "raw": own.tolist(),
            "gain": gain.tolist(),
            "bound": ref.tolist(),
            "forecast": pred.tolist(),
        }
    own = model((*item[:-1], torch.zeros_like(item[-1])))[0]
    prior = (item[-1] - item[-1].max()).div(2.5).asinh() * 1.45 * 0.55
    replay = own + getattr(model, "reward_scale", 0.0) * prior
    torch.testing.assert_close(replay, torch.tensor(p["new"]), rtol=1e-5, atol=1e-6)
    if int(replay.argmax()) != p["selected"]:
        raise ValueError("Displayed action mismatch")
    return {"own": own.tolist(), "prior": prior.tolist()}


def render(n, version="V5"):
    root = ROOT if version == "V5" else Path("runs/v6")
    latest = version in ("V7", "V7i")
    if latest:
        root = Path("runs/v7")
    slug = version.lower().replace("-", "")
    panel = json.loads((root / f"paired-{n}.json").read_text())
    with (root / f"paired-{n}.csv").open() as f:
        data = {(r["role"], r["card"]): r for r in csv.DictReader(f)}
    out = {"n": n, "by_role": {}}
    model = None
    stamp = panel["policy"]
    if version != "V5":
        from v4_train import fingerprint
        from v6_scale import balanced
        from v6_train import restore

        torch.set_num_threads(1)
        if latest:
            from v7_train import restore as continuation

            model = continuation(slug)
        else:
            model = balanced() if version == "V6-R" else restore()
        stamp = panel["models"][slug]
        if stamp != fingerprint(model):
            raise ValueError("Unexpected model for review")
        out["scale"] = float(getattr(model, "reward_scale", 0))
    for c in ROLES:
        records = {
            k: {"name": name(k), "rates": data[c, k], "cases": []} for k in CARDS[c]
        }
        counts = defaultdict(int)
        for s in TEST[:n]:
            d = load(root / "paired" / stamp / f"{c}-{s}.gz")
            if (d["role"], d["seed"], d["policy"], d["agent"]) != (
                c,
                s,
                stamp,
                panel["agent"],
            ):
                raise ValueError("Unmatched record")
            for j, p in enumerate(d["path"]):
                if p["type"] != 10:
                    continue
                opts = [k.removesuffix("_CARD") for k in options(p)]
                for k in records.keys() & set(opts):
                    a = p["selected"]
                    idx = a if opts[a] == k else opts.index(k)
                    group = (k, idx == a, p["act"])
                    # Evaluation only. Include all independent Planner picks in panel order.
                    planner = (
                        (latest or version == "V6")
                        and c == "Silent"
                        and k == "MASTER_PLANNER"
                    )
                    if counts[group] < 4 or (planner and idx == a):
                        row = case(d, j, idx)
                        if model is not None:
                            row.update(score_parts(d, j, model))
                        if planner:
                            row["discard_count"] = round(
                                float(supply(p)[1]) * len(p["deck"])
                            )
                            row["links"] = realization(d, p["seen"], k)[
                                "links_in_fight_after_play"
                            ]
                        records[k]["cases"].append(row)
                        counts[group] += 1
        out["by_role"][c] = list(records.values())
    raw = json.dumps(out, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    html = Path("v5_review.tpl").read_text()
    link = ""
    if version != "V5":
        html = html.replace("V5", version).replace("'v5'", repr(slug))
        if latest:
            link = (
                '<a href="independent.html">独立打分 ↗</a>'
                if version == "V7"
                else '<a href="review.html">有限原版分数 ↗</a>'
            )
            html = html.replace(
                "上表使用全部样本。", "谋划专家另收录全部抓取案例。上表使用全部样本。"
            )
        elif version == "V6":
            link = '<a href="review.html">切换至折中版 ↗</a>'
            html = html.replace(
                "上表使用全部样本。",
                "猎人谋划专家额外收录全部抓取案例。上表使用全部样本。",
            )
        else:
            link = '<a href="independent.html#picks">独立版 · 谋划专家复盘 ↗</a>'
    page = "independent.html" if version in ("V6", "V7i") else "review.html"
    (root / page).write_text(html.replace("__LINK__", link).replace("__REPORT__", raw))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=1000)
    cli.add_argument(
        "--version", choices=("V5", "V6", "V6-R", "V7", "V7i"), default="V5"
    )
    args = cli.parse_args()
    render(args.count, args.version)
