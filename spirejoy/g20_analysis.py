"""Post-hoc review of Graph 19. Does the training objective agree with Pulse?

No actor, reward parameter, high cutoff or evaluation opening is selected here.
Only summary statistics leave the local directory.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g9_use import inspect
from g19_run import FOLDER, ROLES, TEST, read, write
from g20_run import OUT
from joyrm.joy17 import Joy17RewardModel
from kg_report import mesh_observe, strip, thin
from pulse_reward import Pulse, measure, norm_styles, raw_styles
from v9_score import raw

KEYS = (
    "generated_hit_share",
    "recurs_generated",
    "new_instances",
    "joy",
    "pulse",
    "output",
    "engine",
    "synergy",
    "realization",
    "conversion",
    "reuse",
    "bonus",
    "paid",
    "repeat",
    "size",
    "finale",
    "cycle",
    "combo",
)


def generation(boss):
    """Trace actual hit packets from generated cards. No credit for producing one."""
    ev = boss["events"]
    generated = {a[1] for _, (_, _, _, a) in ev if a[0] == "gen"}
    total = sum(max(0, a[2] - max(0, a[3])) for _, (_, _, _, a) in ev if a[0] == "hit")
    if total <= 0:
        raise ValueError("missing effective damage")
    hits = Counter()
    turns = defaultdict(set)
    ids = defaultdict(set)
    for j, i, amount in raw(boss, k=max(r[1][0] for r in ev), detail=True)["ledger"]:
        t, _, _, a = ev[i][1]
        if (
            ev[j][1][-1][0] == "hit"
            and a[0] == "play"
            and a[1] in generated
            and amount > 0
        ):
            hits[a[2]] += amount
            turns[a[2]].add(t)
            ids[a[2]].add(a[1])
    if hits.total() > total:
        raise ValueError("duplicate damage")
    return {"total": total, "hits": hits, "turns": turns, "ids": ids}


def recurrence(bosses):
    a, b = map(generation, bosses)
    common = set(a["hits"]) & set(b["hits"])
    return {
        "generated_hit_share": sum(c["hits"].total() for c in (a, b))
        / (a["total"] + b["total"]),
        "recurs_generated": int(
            any(min(len(v["turns"][k]) for v in (a, b)) >= 2 for k in common)
        ),
        "new_instances": int(
            any(
                all(len(v["turns"][k]) >= 2 and len(v["ids"][k]) >= 2 for v in (a, b))
                for k in common
            )
        ),
    }


def ranks(x):
    """Average ranks in ascending order, including ties."""
    _, idx, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[idx]


def concordance(x, y, seed=2031, draws=2000):
    r, s = ranks(x), ranks(y)
    rng = np.random.default_rng(seed)

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    z = []
    for _ in range(draws):
        t = rng.integers(0, len(r), len(r))
        a, b = ranks(r[t]), ranks(s[t])
        if np.ptp(a) and np.ptp(b):
            z.append(corr(a, b))
    return [corr(r, s), *np.quantile(z, [0.025, 0.975]).tolist()]


def audit(rows, cut):
    x, y = [np.array([d[k] for d in rows]) for k in ("joy", "pulse")]
    h = y >= cut
    n = int(h.sum())
    # Match shortlist lengths within each hero, leave the fixed cutoff intact.
    if not 0 < n < len(rows) or np.sort(x)[-n] == np.sort(x)[-n - 1]:
        raise ValueError("undefined shortlist")
    j = x >= np.sort(x)[-n]
    groups = {
        "both": j & h,
        "joy_only": j & ~h,
        "pulse_only": ~j & h,
        "neither": ~j & ~h,
    }
    gap = (ranks(x) - ranks(y)) / len(x)
    case = {}
    for key, d in (("joy_only", 1), ("pulse_only", -1)):
        if groups[key].any():
            idx = int(np.argmax(np.where(groups[key], d * gap, -np.inf)))
            case[key] = {**rows[idx], "rank_gap": float(gap[idx])}
    return {
        "wins": len(rows),
        "high": n,
        "pulse_cut": cut,
        "matched_joy_cut": float(np.sort(x)[-n]),
        "intersection": int(sum(j & h)),
        "rho_95": concordance(x, y),
        "groups": {
            k: {
                "n": int(m.sum()),
                **{
                    u: float(
                        np.mean([r[u] for r, ok in zip(rows, m, strict=True) if ok])
                    )
                    for u in KEYS
                },
            }
            for k, m in groups.items()
            if m.any()
        },
        "examples": case,
    }


def explain(h, role, key, r):
    from v2_blind import LABELS, deck, name

    s = r["seed"]
    (g,) = read(FOLDER / "guide" / f"{h}-{s}.gz")
    direction = {"joy_only": "训练分更靠前", "pulse_only": "高光分更靠前"}[key]
    cards = "、".join(k + (f" ×{n}" if n > 1 else "") for k, n in deck(g["deck"]))
    lines = [
        f"## {role} · {direction} · {s}",
        f"Joy {r['joy']:.3f}　Pulse {r['pulse']:.3f}　两者胜局排名相差 {abs(r['rank_gap']) * 100:.1f} 个百分点。",
        f"Joy 分项　输出 {r['output']:.3f}　供需 {r['engine']:.3f}　互补 {r['synergy']:.3f}　兑现 {r['realization']:.3f}　转化 {r['conversion']:.3f}　复用 {r['reuse']:.3f}　加分 {r['bonus']:.3f}。",
        f"Pulse 归一化分项　爆发 {r['finale']:.3f}　循环 {r['cycle']:.3f}　组合 {r['combo']:.3f}。",
        f"终局 {len(g['deck'])} 张　{cards}。",
    ]
    for b in g["bosses"].values():
        log = {}
        for _, (t, _, _, a) in b["events"]:
            if a[0] == "play":
                log.setdefault(t, []).append(name(a[2]) + ("·自" if a[3] else ""))
        lines.append("### " + LABELS["encounter"].get(b["boss"] + ".title", b["boss"]))
        v = generation(b)
        hits = "、".join(
            f"{name(k)} {amt} 点（{len(v['ids'][k])} 个实例，{len(v['turns'][k])} 回合）"
            for k, amt in v["hits"].most_common()
        )
        if hits:
            lines.append(f"可追踪的生成牌输出　{hits}。本战总有效伤害 {v['total']}。")
        lines.extend(f"第 {t} 回合　" + " → ".join(plays) for t, plays in log.items())
    return lines


def main():
    old = json.loads(Path("results/graph19.json").read_text())["cells"]["guide"]
    use = json.loads(Path("results/graph19-use.json").read_text())["guide"]
    catalog = graph()
    rm = Joy17RewardModel()
    out = {}
    review = [
        "# Graph 19 · 两套评分对同一场胜利的分歧",
        "每个角色按固定 Pulse 门槛取高光胜局，再按 Joy 取等量高分胜局。两个方向各展示仅进入一个名单且排名差最大的例子。例子经过挑选，不代表平均水平。·自 表示自动打出。未记录的遗物和间接影响不作推断。",
    ]
    for h in ROLES:
        p = Pulse(h)
        runs = []
        for s in TEST:
            (g,) = read(FOLDER / "guide" / f"{h}-{s}.gz")
            if not g["won"]:
                continue
            stats = inspect(g, catalog)
            g.pop("kg")
            result = rm.evaluate(g)
            rule = result["rule17"]
            x = measure(thin(mesh_observe.strip(strip(g))))
            peak, cycle, combo = norm_styles(raw_styles(x), p.reference["knots"])
            runs.append(
                dict(
                    seed=s,
                    **recurrence(g["bosses"].values()),
                    pulse=p.score(x),
                    paid=stats["all_paid"],
                    repeat=stats["all_repeat"],
                    size=len(g["deck"]),
                    finale=peak,
                    cycle=cycle,
                    combo=combo,
                    **{k: rule[k] for k in KEYS if k in rule},
                )
            )
        v = out[h] = audit(runs, p.reference["cut"])
        if (
            any(v[k] != old[h][k] for k in ("wins", "high"))
            or abs(np.mean([r["joy"] for r in runs]) - old[h]["avg"]["J"]) > 1e-8
        ):
            raise ValueError("historical scoring mismatch")
        if any(
            sum(r[k] for r in runs) != use[h]["all_" + k] for k in ("paid", "repeat")
        ):
            raise ValueError("transfer definition changed")
        print(h, v["rho_95"], v["intersection"], v["high"], flush=True)
        for key, r in v.pop("examples").items():
            review.extend(explain(h, {"Ironclad": "战士", "Silent": "猎人"}[h], key, r))
    write(Path("results/graph20-audit.json"), out)
    (OUT / "review.md").write_text("\n\n".join(review) + "\n")


if __name__ == "__main__":
    main()
