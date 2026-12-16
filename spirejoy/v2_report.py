"""Paired estimates. The human endpoint is deliberately left missing."""

import csv
import json
from collections import Counter

import numpy as np

from v2_blind import name
from v2_env import DEV, ROLES, ROOT, TEST, load
from v2_signal import V, clean, opt, stats


def summarize(ds):
    info = [stats(d) for d in ds]
    picks = [p for d in ds for p in d["path"] if p["type"] == 10]
    shop = [p for d in ds for p in d["path"] if p["type"] == 14]
    wins = [s for s in info if s["win"]]
    selected = Counter()
    offered = Counter()
    for p in picks:
        options = [
            V[opt(p, j)][1] if k == 17 else f"other_{k}"
            for j, k in enumerate(p["kinds"])
        ]
        offered.update(set(options))
        selected[options[p["selected"]]] += 1

    def frac(ps):
        return (
            sum(p["kinds"][p["selected"]] == 18 for p in ps) / len(ps) if ps else None
        )

    out = {
        "n": len(ds),
        "wins": len(wins),
        "rate": len(wins) / len(ds),
        "win_size": float(np.mean([s["size"] for s in wins])) if wins else None,
        "skip": frac(picks),
        "late_skip": frac([p for p in picks if p["act"] == 3]),
        "shop_remove_per_run": sum(p["kinds"][p["selected"]] == 27 for p in shop)
        / len(ds),
        "picks": len(picks),
        "observed_human_joy": None,
    }
    for key in ("dead", "repeat", "pace", "peak", "proxy"):
        out[key] = float(np.mean([s[key] for s in wins])) if wins else None
    out["mean_return"] = float(np.mean([s["value"] for s in info]))
    return out, offered, selected, info


def report(name, phase="dev", count=None):
    rows = []
    result = {}
    for role in ROLES:
        seeds = (DEV if phase == "dev" else TEST)[:count]
        paths = [f"{role}-{s}.gz" for s in seeds]
        prefix = ROOT / (phase + "_" + name)
        ref = ROOT / (phase + "_base")
        paths = [p for p in paths if (prefix / p).exists() and (ref / p).exists()]
        if not paths:
            continue
        a, ao, ap, x = summarize([load(ref / p) for p in paths])
        b, bo, bp, y = summarize([load(prefix / p) for p in paths])
        diff = np.array([s["win"] - r["win"] for r, s in zip(x, y, strict=True)])
        ci = np.quantile(
            np.random.default_rng(7319).choice(diff, (3000, len(diff))).mean(1),
            [0.025, 0.975],
        )
        tv = 0.0
        for k in sorted(ao.keys() | bo.keys()):
            if k.startswith("other_"):
                continue
            tv += (
                abs(
                    ap[k]
                    / max(
                        1,
                        sum(n for key, n in ap.items() if not key.startswith("other_")),
                    )
                    - bp[k]
                    / max(
                        1,
                        sum(n for key, n in bp.items() if not key.startswith("other_")),
                    )
                )
                / 2
            )
            rows.append(
                [
                    role,
                    name_for(k),
                    k,
                    ao[k],
                    ap[k],
                    ap[k] / ao[k] if ao[k] else "",
                    bo[k],
                    bp[k],
                    bp[k] / bo[k] if bo[k] else "",
                ]
            )
        result[role] = {
            "base": a,
            "model": b,
            "win_delta_ci": ci.tolist(),
            "new_wins": int(sum(diff > 0)),
            "lost_wins": int(sum(diff < 0)),
            "pick_TV": tv,
        }
    stem = ROOT / f"{phase}-{name}"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2))
    with stem.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "角色",
                "名称",
                "ID",
                "原版出现",
                "原版抓取",
                "原版抓率",
                "新版出现",
                "新版抓取",
                "新版抓率",
            ]
        )
        w.writerows(rows)
    return result


def name_for(k):
    return name(k.removesuffix("_CARD"))


def audit():
    rows = []
    data = json.loads((ROOT / "feedback.json").read_text())
    for key, r in data.items():
        d = load(ROOT / f"review/{key}.gz")
        groups = {}
        for x in d["trace"]:
            groups.setdefault((x[0], x[2]), []).append(x)
        for k in sorted({clean(k) for k, _ in d["deck"]}):
            seen = plays = held = late = 0
            for group in groups.values():
                seen += any(clean(card) == k for row in group for card in row[9])
                for row in group:
                    if row[6] == "play" and row[4] and clean(row[4]) == k:
                        plays += 1
                        if row[1] == "boss" and row[8] == 3:
                            late += 1
                held += group[-1][6] == "end_turn" and any(
                    clean(card) == k for card in group[-1][9]
                )
            rows.append(
                [
                    key,
                    r["score"],
                    r["old"],
                    len(d["deck"]),
                    name(k),
                    seen,
                    plays,
                    held,
                    late,
                ]
            )
    with (ROOT / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "原局",
                "你的分数",
                "旧规则命中",
                "终局牌数",
                "终局卡牌",
                "见于多少回合",
                "全局主动打出次数",
                "结束回合还在手中",
                "三幕Boss主动打出次数",
            ]
        )
        w.writerows(rows)


if __name__ == "__main__":
    import sys

    audit()
    print(json.dumps(report(*sys.argv[1:]), indent=2))
