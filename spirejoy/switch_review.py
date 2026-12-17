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


def describe(g, rule, *, detailed=False):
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
                    label = name(e[2]) + (f" #{e[1]}" if detailed else "")
                    row[5].append(label + ("·自" if e[3] else ""))
                if detailed:
                    if e[0] == "hit":
                        loss = max(0, e[2] - max(e[3], 0))
                        if loss:
                            row[5].append(f"敌方 −{loss}")
                    elif e[0] == "burn":
                        row[5].append(f"消耗 {name(e[2])} #{e[1]}")
                    elif e[0] == "draw" and not e[3]:
                        row[5].append(f"抽 {name(e[2])} #{e[1]}")
                    elif e[0] == "discard":
                        row[5].append(f"弃 {name(e[2])} #{e[1]}")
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


def comparison(
    root, labels, starts, files, report, *, engine=None, detailed=False, annotate=None
):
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
                r = describe(g, rule, detailed=detailed)
                if "fork" in g or sum(n for c, n in r["cards"]) != r["size"]:
                    raise ValueError("invalid opening")
                tally[label].update(wins=int(g["won"]), proxy_high=int(r["high"]))
                if engine:
                    r["engine"] = round(engine(g, role), 5)
                if annotate:
                    annotate(r, g, role)
                row[label] = r
            data[role][s] = row
        for label, counts in tally.items():
            ref = report["roles"][role]["policies"][label]
            if any(v != ref[k] for k, v in counts.items()):
                raise ValueError("different outcome summary")
    return data


def write_review(data, root, variant):
    page = Path(__file__).with_suffix(".html").read_text()
    options = {
        "win": "纯胜负",
        "instinct": "原版 Instinct",
        "pulse": "Pulse 规则",
        "start": "训练起点",
    }
    if variant == "tempo":
        options.update(short="纯胜负 · 同步数", relay="Relay")
    if variant == "compass":
        options = {
            "win": "纯胜负 · 原权重",
            "weak_rules": "规则 · 1/8",
            "weak_win": "纯胜负 · 1/8",
            "tempo": "Tempo",
            "instinct": "原版 Instinct",
        }
    if variant == "cascade":
        options = {"win": "纯胜负", "compass": "Compass", "instinct": "原版 Instinct"}
    if variant == "accord":
        options = {
            "paired_win": "复测 · 纯胜负",
            "cascade": "单策略 · Cascade",
            "win": "单策略 · 纯胜负",
            "instinct": "原版 Instinct",
        }
    if variant == "reprise":
        options = {
            "paired_win": "复测 · 纯胜负",
            "accord": "Accord",
            "instinct": "原版 Instinct",
        }
    if variant == "orbit":
        options = {
            "orbit_win": "扩充 · 纯胜负",
            "reprise": "Reprise",
            "paired_win": "原数据 · 纯胜负",
            "instinct": "原版 Instinct",
        }
    if variant in ("duet", "pivot"):
        options = {
            "duet_win": "Duet · 纯胜负",
            "orbit": "Orbit",
            "orbit_win": "Orbit · 纯胜负",
            "rules_build": "Orbit 构筑 · 纯胜负战斗",
            "rules_combat": "纯胜负构筑 · Orbit 战斗",
            "instinct": "原版 Instinct",
        }
    if variant == "pivot":
        options = {
            "pivot_win": "Pivot · 纯胜负",
            "fixed": "固定尺度",
            "fixed_win": "固定尺度 · 纯胜负",
            "duet": "Duet",
            "duet_win": "Duet · 纯胜负",
            "instinct": "原版 Instinct",
        }
    active = "rules" if variant == "compass" else variant
    for role in ROLES:
        if any(set(item) != {active, *options} for item in data[role].values()):
            raise ValueError("missing review variant")
    title = "规则 · 原权重" if variant == "compass" else variant.title()
    options = {active: title, **options}
    page = (
        page.replace("__COUNT__", str(len(data["Ironclad"])))
        .replace("__BADGE__", variant.upper())
        .replace(
            "__OPTIONS__",
            "".join(f'<option value="{k}">{v}</option>' for k, v in options.items()),
        )
    )
    hint = "同状态分叉后由两套策略接手，按前四次续局中首选互换的幅度排序。复核另跑两次，仅更换策略抽样，不更换游戏开局。"
    engine = ""
    labels = "Pulse 与 Tempo"
    if variant in ("tempo", "compass"):
        hint = "查看训练用的所有分叉。每个选项均从相同的状态继续，分别比较通关和两套规则对同一批结果的评分。按开局顺序排列。单次尝试只能说明一种可能。"
        engine = (
            "运转分 E 观察补充手牌后实际打出并造成有效伤害的回合，未计入高分胜判定。"
        )
    if variant == "cascade":
        hint = "训练时同一局面下的所有合法选项都尝试过。下方显示同一批模拟续局用不同规则计分的结果。Tempo 是 Compass 所用的规则。"
        engine = "连锁分 C 单独显示，不改变高分门槛。逐回合标注只统计补牌后能追到同回合实际扣血的出牌次数。相同出牌的多段命中合并。"
        labels = "Pulse、Tempo 和 Cascade"
    if variant in ("accord", "reprise", "orbit", "duet", "pivot"):
        items = [m for k in ROLES for m in data["menus"][k]]
        crossed = sum(len(m["streams"]) > 2 for m in items)
        hint = f"{len(items)} 个训练局面均尝试全部选项。{crossed} 个另用第二套打法接手。A 和 B 分别是两套续局策略，比较同一个选项换打法后能否兑现。"
        engine = "连锁分 C 单独显示，不改变高分胜门槛。"
    if variant in ("reprise", "orbit", "duet", "pivot"):
        engine += "跨回合分 I 看同一张实体牌在一场战斗中是否多次供给或兑现。下方列出该实例的所有有效回合，分数只取贡献最大的两个回合。"
    menu_note = (
        "每个选项的分数含败局，胜负只计通关，规则回报另计运转等表现。合并列对两套打法等权。两种打法共用随机流，不能当作独立开局。下方评测另用新开局。"
        if variant in ("accord", "reprise", "orbit", "duet", "pivot")
        else "末列均含失败局，依次为平均胜负、__LABELS__ 终局回报，以及固定高分胜占尝试数。每个局面用相同的续局策略比较全部合法选项。下方自主评测另用新开局。"
    )
    if variant in ("duet", "pivot"):
        triples = sum(len(m["streams"]) == 8 for m in items)
        hint = f"{len(items)} 个训练局面都试过全部选项。{crossed - triples} 个局面有 A、B 两种后续打法，另有 {triples} 个局面比较 A 和两种 Orbit 组合。"
        engine += "互补分 E 看同一条伤害路径上能否追溯到两种不同的资源使用。所有打法均按 Duet 规则重算。"
        menu_note = "A 是采样策略。每列都含败局，合并列对各打法等权，复用同一开局的结果彼此相关。下方自主评测使用另一批开局。"
    page = page.replace("__MENU_NOTE__", menu_note)
    detail = (
        "战斗中 # 后是场内实体编号，·自 表示自动打出。箭头表示事件顺序，可能包含其他伤害来源。"
        if variant
        in ("compass", "cascade", "accord", "reprise", "orbit", "duet", "pivot")
        else ""
    )
    page = (
        page.replace("__HINT__", hint)
        .replace("__ENGINE__", engine)
        .replace("__DETAIL__", detail)
        .replace("__LABELS__", labels)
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
