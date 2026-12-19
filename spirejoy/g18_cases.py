"""Post-evaluation audit of rare reward choices. Mechanics and decisions stay untouched."""

import json
import os
import subprocess
from pathlib import Path

from g15_build import BUILD, SOURCE, replace
from g18_run import ACTORS, FOLDER, OUT, ROLES, TEST, read, weights, write

EXAMPLE = SOURCE.with_name("legal18.rs")
EXE = BUILD / "target/release/examples/legal18"
MARKER = "counts[usize::from(row.is_combat)] += 1;"
AUDIT = r"""
if let Some(fight) = path.history.current {
    if d.dtype == dt::COMBAT_TURN {
        let state = path.env.rm().combat.as_ref().unwrap();
        let hand: Vec<_> = state.player.hand.iter().map(|u| u.get()).collect();
        let actions: Vec<_> = d.actions.iter().zip(&d.classes)
            .filter(|(a,_)| a["action"] == "play")
            .map(|(a,k)| (hand[a["card_index"].as_u64().unwrap() as usize], k))
            .collect();
        eprintln!("legal18 {}", json!([fight,d.combat.as_ref().unwrap().turn,hand,actions,z,c]));
    }
}
"""


def build():
    EXAMPLE.write_text(replace(SOURCE.read_text(), [(MARKER, MARKER + AUDIT)]))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", EXAMPLE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "legal18",
            "--offline",
            "--locked",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def replay(h, s, g):
    a, b, d = weights(ACTORS["guide"])
    out = subprocess.run(
        [EXE, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        capture_output=True,
        check=True,
        env=dict(
            os.environ,
            SPIRE_RELATION=str(FOLDER / "guide" / "relation.json"),
            VECLIB_MAXIMUM_THREADS="1",
        ),
    )
    if json.loads(out.stdout) != g:
        raise ValueError("audit instrumentation changed the run")
    return [
        json.loads(line[8:])
        for line in out.stderr.decode().splitlines()
        if line.startswith("legal18 ")
    ]


def opportunities(boss, rows, card):
    """Count distinct turns with a legal play class. Repeated prompts are correlated."""
    from statistics import median

    start, n = boss["original"]
    seen = [
        (t, a)
        for _, (t, _, _, a) in boss["events"]
        if a[0] in {"draw", "play", "discard"}
        and a[2] == card
        and start <= a[1] < start + n
    ]
    ids = {a[1] for _, a in seen}
    draws = sum(a[0] == "draw" for _, a in seen)
    played = [t for t, a in seen if a[0] == "play"]
    discarded = [t for t, a in seen if a[0] == "discard"]
    held = set()
    legal = set()
    selected = 0
    gaps = []
    for _, t, hand, actions, scores, chosen in rows:
        if ids.intersection(hand):
            held.add(t)
        classes = {k for uid, k in actions if uid in ids}
        if classes:
            legal.add(t)
            selected += int(chosen in classes)
            gaps.append(scores[chosen] - max(scores[k] for k in classes))
    if selected > len(played):
        raise ValueError("class and executed play disagree")
    return {
        "draws": draws,
        "held_turns": sorted(held),
        "legal_turns": sorted(legal),
        "legal_rows": len(gaps),
        "median_gap": median(gaps) if gaps else None,
        "chosen": selected,
        "played": played,
        "discarded": discarded,
    }


def describe(h, s, g, j, card):
    from tempfile import TemporaryDirectory

    import numpy as np

    from g15_build import BIN
    from g15_model import signal
    from switch_review import display_menu
    from v2_blind import deck, name
    from v8_model import N
    from v9_data import decode

    turns = replay(h, s, g)
    a, b, d = weights(ACTORS["guide"])
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "menu.bin"
        check = json.loads(
            subprocess.check_output(
                [BIN, a, b, h, str(s), "panel", dest, "--draft", d],
                env=dict(
                    os.environ,
                    SPIRE_RELATION=str(FOLDER / "guide" / "relation.json"),
                    VECLIB_MAXIMUM_THREADS="1",
                ),
            )
        )
        if check["deck"] != g["deck"] or [x[:4] for x in check["picks"]] != [
            x[:4] for x in g["picks"]
        ]:
            raise ValueError("menu replay diverged")
        menus = list(decode(dest))
    records = []
    for pos, (menu, p, x) in enumerate(zip(menus, g["picks"], g["kg"], strict=True)):
        if pos < j:
            continue
        held, relics, offers = display_menu(menu, N.C)
        if sum(held.values()) != len(x[1]) or menu["a"] != p[3]:
            raise ValueError("unaligned menu")
        if pos == j:
            origin, items = held, relics
        records.append(
            {
                "floor": p[1],
                "offers": offers,
                "choice": p[3],
                "off": int(np.argmax(x[3])),
                "base": x[3],
                "support": signal(np.array(x[4])).tolist(),
                "final": x[-1],
            }
        )
    bosses = [
        opportunities(b, [r for r in turns if r[0] == int(key)], card)
        for key, b in sorted(g["bosses"].items(), key=lambda p: int(p[0]))
    ]
    return {
        "hero": h,
        "seed": s,
        "card": name(card),
        "before": origin,
        "relics": items,
        "reward_menus": records,
        "end": dict(deck(g["deck"])),
        "won": g["won"],
        "bosses": bosses,
    }


def render(results):
    text = [
        "# 只在奖励菜单抓过一次的牌，最后打出来了吗",
        "范围限于社区对照表中本轮各角色 1,000 局只抓了一次的牌。只复核已完成的模拟，未改变选择。关图列为这一手单独关图，后续均取实际开图路径。分差按当下最高分减去打出该牌的最高分。数值越大，当前策略越不愿打出。只看第三幕 Boss 战有多个动作类别的出牌决策，自动操作和单选不在合法机会计数里。",
    ]

    def labels(cards):
        return "、".join(c + (f" ×{n}" if n > 1 else "") for c, n in cards.items())

    for g in results:
        text.extend(
            [
                f"## {g['card']} · {g['hero']} {g['seed']}",
                "拿牌前 "
                + str(sum(g["before"].values()))
                + " 张　"
                + labels(g["before"]),
                "遗物　" + "、".join(g["relics"]),
                "终局 " + str(sum(g["end"].values())) + " 张　" + labels(g["end"]),
            ]
        )
        rows = ["| 层 | 奖励选项 | 同手关图 | 实际选择 |", "|---|---|---|---|"]
        for r in g["reward_menus"]:
            o = r["offers"]
            rows.append(
                f"| {r['floor']} | {' / '.join(o)} | {o[r['off']]} | {o[r['choice']]} |"
            )
        text.append("\n".join(rows))
        for i, b in enumerate(g["bosses"], 1):

            def fmt(field, b=b):
                return "、".join(map(str, b[field])) or "无"

            gap = (
                "无可比较动作"
                if b["median_gap"] is None
                else f"分差中位数 {b['median_gap']:.2f}"
            )
            text.append(
                f"Boss {i}　抽到 {b['draws']} 次。可打回合 {fmt('legal_turns')}。共 {b['legal_rows']} 个决策点，{gap}。打出回合 {fmt('played')}。弃掉回合 {fmt('discarded')}。"
            )
    return "\n\n".join(text) + "\n"


def main():
    from g5_evidence import selected

    cards = json.loads(Path("results/graph18-cards.json").read_text())
    reference = json.loads(Path("results/graph15.json").read_text())["community"]
    results = []
    for h in ROLES:
        names = {k for k in reference[h] if cards[h][k]["taken"] == 1}
        if not names:
            continue
        for s in TEST:
            (g,) = read(FOLDER / "guide" / f"{h}-{s}.gz")
            for i, p in enumerate(g["picks"]):
                k = selected(p)
                if k in names:
                    results.append(describe(h, s, g, i, k))
                    names.remove(k)
                    print(k, results[-1]["bosses"], flush=True)
            if not names:
                break
        if names:
            raise ValueError("not all rare choices observed")
    write(OUT / "cases.json", results)
    (OUT / "cases.md").write_text(render(results))


if __name__ == "__main__":
    build()
    main()
