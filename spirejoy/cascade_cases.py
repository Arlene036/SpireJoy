"""Local-only review of all crossed continuations, with the original public menu."""

from cascade_reward import Cascade
from cascade_transfer import LABELS, ROOT, inspect, plan
from switch_review import display_menu
from v2_blind import entity
from v9_collect import ROLES, read
from v9_data import decode


def next_picks(run):
    selected = []
    for _, floor, opts, action, _ in run["picks"][:3]:
        kind, code = opts[action]
        card = (
            entity(code) if kind == 17 else ("跳过" if kind == 18 else f"选项 {kind}")
        )
        selected.append(f"{floor}层 {card}")
    return " → ".join(selected) or "无后续奖励抓牌"


def render():
    from v8_model import N

    inspect()
    lines = [
        "# 同一张牌抓完，换谁接手",
        "",
        "每个选项各试两次。左边由纯胜负模型接手，右边由 Cascade 接手。两边都从同一状态开始，先执行表中选项，再由各自策略完成整局。后续选择最多列三次。两边使用相同的随机流起点，之后的路线和抽样可能不同。每格只有一条记录，不能当作胜率。",
        "",
        "通关后统一按固定分 S 和连锁分 C 中较高的一项计质量，回报为 0.2 加质量的 0.8 倍。未通关为零。粗体行表示两边胜负不同。",
    ]
    for key, i in sorted(plan().items()):
        role = key.split("-")[0]
        rule = Cascade(role)
        dirs = [ROOT / ("transfer-" + tag) for tag in LABELS]
        parent, *left = read(dirs[0] / (key + ".gz"))
        _, *right = read(dirs[1] / (key + ".gz"))
        act, floor, _, _, _ = next(m for m in parent["picks"] if m[-1] == i)
        row = next(r for r in decode(dirs[0] / (key + ".bin")) if r["index"] == i)
        cards, relics, offers = display_menu(row, N.C)
        hero = "战士" if role == ROLES[0] else "猎人"
        lines += [
            "",
            f"## {hero} · 第 {act} 幕 {floor} 层 · {key.split('-')[1]}",
            "",
            f"选牌前 {cards.total()} 张　"
            + "、".join(c + (f" ×{n}" if n > 1 else "") for c, n in cards.items()),
            "",
            "遗物　" + ("、".join(relics) or "无"),
            "",
            "| 当前选项 | 纯胜负接手 | Cascade 接手 |",
            "| --- | --- | --- |",
        ]
        for choice, a, b in zip(offers, left, right, strict=True):
            cells = [f"**{choice}**" if a["won"] != b["won"] else choice]
            for g in [a, b]:
                reward = 0.2 * int(g["won"]) + 0.8 * rule.target(g)
                status = "通关" if g["won"] else f"止于 {g['floor']} 层"
                cells.append(
                    f"{status} · {reward:.3f} · 终局 {len(g['deck'])} 张<br>{next_picks(g)}"
                )
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / "handoff.md").write_text(render())
