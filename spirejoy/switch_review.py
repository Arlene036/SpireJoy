"""Local-only human-readable review for matched openings, isolated from training."""

import json
from collections import Counter
from pathlib import Path

from pulse_reward import Pulse
from soft_fit import check
from switch_collect import ROOT
from switch_reward import overlap, shares
from switch_trial import PANEL_NEW, POLICIES, exports
from v2_blind import LABELS, deck, entity, name
from v9_collect import ROLES, read


def describe(g, rule):
    won = g["won"]
    joy = rule.target(g)
    offers = []
    for _, floor, opts, a, _ in g["picks"]:
        labels = [
            entity(i) if k == 17 else "跳过" if k == 18 else f"选项 {k}"
            for k, i in opts
        ]
        offers.append([floor, labels, a])
    fights = []
    recurring = []
    if won:
        both = None
        for key in sorted(g["bosses"], key=int):
            b = g["bosses"][key]
            hits = shares(b)
            both = (
                hits
                if both is None
                else tuple(x & y for x, y in zip(both, hits, strict=True))
            )
            title = LABELS["encounter"].get(b["boss"] + ".title", b["boss"])
            turns = {}
            for _, (t, en, _, e) in b["events"]:
                if t < 1:
                    continue
                row = turns.setdefault(t, [t, 0, 0, 0, 0, []])
                if e[0] == "draw" and not e[3]:
                    row[1] += 1
                elif e[0] == "discard":
                    row[2] += 1
                elif e[0] == "gain":
                    row[3] += max(0, e[1])
                elif e[0] == "hit":
                    row[4] += max(0, e[2] - max(e[3], 0))
                elif e[0] == "play":
                    row[5].append(name(e[2]) + ("·自" if e[3] else ""))
            fights.append([title, list(turns.values())])
        recurring = [
            [[name(k), round(p, 6)] for k, p in hist.most_common()] for hist in both
        ]
    return {
        "won": won,
        "floor": g["floor"],
        "high": won and joy >= rule.reference["cut"],
        "score": round(joy, 5),
        "overlap": round(sum(overlap(g)) / 2, 6),
        "size": len(g["deck"]),
        "cards": deck(g["deck"]),
        "remove": g["removals"],
        "offers": offers,
        "repeat": recurring,
        "battles": fights,
    }


def display_menu(r, c):
    ids = r["cat"][:, c.XC["X_ID_MAIN"]]
    levels = r["cat"][:, c.SCTX_SLOTS.index("upgraded")]
    offered = {j for j, k in zip(r["cls_tok"], r["cls_kind"], strict=True) if k == 17}
    labels = {
        j: entity(int(ids[j])) + ("+" if levels[j] == 1 else "")
        for j, sec in enumerate(r["sec"])
        if sec == c.SEC["DECK"] or j in offered
    }
    decklist = Counter()
    relics = []
    for j, sec in enumerate(r["sec"]):
        if sec == c.SEC["DECK"]:
            decklist[labels[j]] += round(float(r["cont"][j, c.SCTX_C["COUNT"]]) * 5)
        if sec == c.SEC["RELIC"]:
            relics.append(entity(int(ids[j])))
    offers = [
        labels[j] if kind == 17 else "跳过" if kind == 18 else f"选项 {kind}"
        for j, kind in zip(r["cls_tok"], r["cls_kind"], strict=True)
    ]
    return decklist, relics, offers


def example_menus():
    """Show all fork menus, ordered solely using discovery streams."""
    from switch_audit import MIX, best, observations
    from switch_collect import SOURCE
    from v8_model import N
    from v9_data import decode

    def score(g):
        return [
            [int(w), len(g), round(float(v), 4)]
            for w, v in zip(g[:, :, 0].sum(0), (g @ MIX).mean(0), strict=True)
        ]

    c = N.C
    results = {k: [] for k in ROLES}
    last = None
    for role, start, i, act, x, y, hold_x, hold_y in observations():
        if (role, start) != last:
            p = SOURCE / f"{role}-{start}.gz"
            parent, *branches = read(p)
            roots = {g["fork"][0] for g in branches}
            menus = {
                r["index"]: r
                for r in decode(p.with_suffix(".bin"))
                if r["index"] in roots
            }
            floors = {idx: floor for _, floor, _, _, idx in parent["picks"]}
            last = role, start
        r = menus[i]
        decklist, relics, offers = display_menu(r, c)
        a, b = [(g @ MIX).mean(0) for g in (x, y)]
        gap = max(min(a[j] - a[k], b[k] - b[j]) for j in best(a) for k in best(b))
        results[role].append(
            {
                "floor": floors[i],
                "act": act,
                "size": decklist.total(),
                "cards": list(decklist.items()),
                "relics": relics,
                "offers": offers,
                "streams": [score(g) for g in (x, y, hold_x, hold_y)],
                "gap": float(gap),
            }
        )
    for items in results.values():
        items.sort(key=lambda r: -r["gap"])
    return results


def comparison(root, labels, starts, files, report, *, engine=None):
    paths = {k: root / ("eval-" + k) for k in labels}
    for k, path in paths.items():
        check(path, files(k), starts, "eval")
    data = {}
    for role in ROLES:
        rule = Pulse(role)
        tally = {k: Counter() for k in paths}
        data[role] = {}
        for s in starts:
            row = {}
            for label, path in paths.items():
                (g,) = read(path / f"{role}-{s}.gz")
                r = describe(g, rule)
                if "fork" in g or sum(n for c, n in r["cards"]) != r["size"]:
                    raise ValueError("invalid opening")
                tally[label].update(wins=int(g["won"]), proxy_high=int(r["high"]))
                if engine:
                    r["engine"] = round(engine(g, role), 5)
                row[label] = r
            data[role][s] = row
        for label, counts in tally.items():
            ref = report["roles"][role]["policies"][label]
            if any(v != ref[k] for k, v in counts.items()):
                raise ValueError("different outcome summary")
    return data


def write_review(data, root, variant):
    page = Path(__file__).with_suffix(".html").read_text()
    page = (
        page.replace("__ACTIVE__", variant)
        .replace("__TITLE__", variant.title())
        .replace("__BADGE__", variant.upper())
    )
    page = page.replace(
        "__PREVIOUS__",
        '<option value="short">纯胜负 · 同步数</option><option value="relay">Relay</option>'
        if variant == "tempo"
        else "",
    )
    page = page.replace(
        "__HINT__",
        "查看训练用的所有分叉。每个选项均从相同的状态继续，分别比较通关和两套规则对同一批结果的评分。按开局顺序排列。单次尝试只能说明一种可能。"
        if variant == "tempo"
        else "同状态分叉后由两套策略接手，按前四次续局中首选互换的幅度排序。复核另跑两次，仅更换策略抽样，不更换游戏开局。",
    )
    page = page.replace(
        "__ENGINE__",
        "运转分 E 观察补充手牌后实际打出并造成有效伤害的回合，未计入高分胜判定。"
        if variant == "tempo"
        else "",
    )
    content = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    (root / "review.html").write_text(page.replace("__REPORT__", content))


def generate():
    report = json.loads(Path("results/switch.json").read_text())
    data = comparison(ROOT, POLICIES, PANEL_NEW, exports, report)
    data["menus"] = example_menus()
    write_review(data, ROOT, "relay")


if __name__ == "__main__":
    generate()
