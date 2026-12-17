"""Create comparable public tables after a scheduled diagnostic endpoint."""

import csv
import json
import shutil
from pathlib import Path

from v5_report import CARDS
from v9_collect import PANEL, ROLES, ROOT
from v9_eval import report

NAMES = {
    "JUGGLING": "杂耍",
    "THRASH": "痛殴",
    "STOKE": "添柴",
    "BLOODLETTING": "放血",
    "MASTER_PLANNER": "谋划专家",
    "CORROSIVE_WAVE": "腐蚀波",
    "GRAND_FINALE": "华丽收场",
    "ADRENALINE": "肾上腺素",
    "ACROBATICS": "杂技",
    "PREPARED": "早有准备",
    "ENVENOM": "涂毒",
}


def counts(row, k):
    a, b = row[k + "_taken"], row[k + "_offered"]
    if not b or int(b) == 0:
        return "—"
    return f"{a}/{b} ({int(a) / int(b):.1%})"


def diagnostics(dest, stats, n):
    stability = json.loads((dest / "v9-stability.json").read_text())
    if stability["updates"] != n:
        raise ValueError("rerun v9_stability.py at this endpoint")
    exposure = {
        (r["role"], r["card"]): r
        for r in csv.DictReader((dest / "v9-exposure.csv").open())
    }
    margins = {
        (r["role"], r["card"], r["policy"]): r
        for r in csv.DictReader((dest / "v9-margins.csv").open())
        if r["stratum"] == "all"
    }
    out = [
        "### 牌组成型与收手",
        "",
        "|角色|策略|胜局中少于 30 张|商店删牌 / 总开局|首幕跳过|二幕跳过|三幕跳过|社区等权差 pp|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for role, name in zip(ROLES, ["战士", "猎人"], strict=True):
        for k, values in stats[role]["policies"].items():
            skips = "|".join(f"{a}/{b}" for a, b in values["act_skips"])
            equal = stats[role]["community_gap"][k]["equal_pp"]
            out.append(
                f"|{name}|{k}|{values['under30']}/{values['wins']}|{values['shop_removals']}/{values['runs']}|{skips}|{equal:.2f}|"
            )
    out += [
        "",
        "### 见到、分叉、形成偏好、改变首选是四件事",
        "",
        f"前 {n} 轮，母线计自然提供的菜单，分叉计实际抽中的菜单。正向与反向计通过门槛的选项对，同一张牌可能在一个菜单同时有正向和反向比较。打出统计强制试选后、第三幕 Boss 日志里出现过同名牌的续局数，分母含未到达的局。其他副本可能同名。最后两列取独立历史菜单，在同一个状态、同一组选项下比较 V8-B 和主组第 {n} 次更新。差距是首选 logit 减该牌最佳 logit 的中位数，0 表示并列或首选。",
        "",
        "|卡牌|母线见到|分叉|打出 / 续局|正向对|反向对|固定菜单抓取变化|首选差距变化|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ROLES:
        for c in CARDS[r]:
            e = exposure[r, c]
            a, b = margins[r, c, "V8-B"], margins[r, c, f"V9-{n}"]
            assert a["offers"] == b["offers"]
            out.append(
                f"|{NAMES[c]}|{e['natural_offers']}|{e['fork_menus']}|{e['same_name_played']}/{e['forced']}|{e['positive_pairs']}|{e['negative_pairs']}|{a['taken']}→{b['taken']} / {a['offers']}|{float(a['median_gap']):.2f}→{float(b['median_gap']):.2f}|".replace(
                    "|0/0|", "|—|"
                )
            )
    out += [
        "",
        "[全牌探索记录](results/v9-exposure.csv) · [同菜单差距与概率](results/v9-margins.csv)。这些都是训练完成后的观察。固定菜单中有 6 次谋划专家出现在至少两张指定弃牌示例牌的套牌，示例只统计生存者、早有准备、杂技和计算下注。样本少，也没有控制其余牌和遗物，不能用来推断因果。",
        "",
        "### 排序信号能否复现",
        "",
        "保留每次回报差的绝对值，枚举四次方向独立随机交换的全部 16 种组合，算出原门槛下期望通过的对数。这个参照只衡量门槛有多宽松，不能直接估算错标率。另做留一检验，轮换保留一次，只用另外三次同向且平均差至少 0.10 的比较预测留出的那次。下表的胜平负均指预测方向上的回报差，区间按母线成组重抽样 2,000 次。四个留出位置有重叠，不能当作独立开局。两边全赢条件用到了四次胜负，解释限于同胜子集。",
        "",
        "|角色|范围|通过 / 可比对|方向随机时期望通过|留出胜 / 平 / 负|三次平均差|留出平均差 [95% 区间]|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for role, name in zip(ROLES, ["战士", "猎人"], strict=True):
        for key, desc in [("all", "全部"), ("both_win", "两边均 4 胜")]:
            s = stability[role][key]
            lo, hi = s["heldout_ci"]
            out.append(
                f"|{name}|{desc}|{s['eligible']}/{s['comparisons']}|{s['random_sign_expected']:.1f}|{s['heldout_better']} / {s['heldout_ties']} / {s['heldout_worse']}|{s['fit_mean']:.3f}|{s['heldout_mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]|"
            )
    out += [
        "",
        "### 对同一批训练菜单，更新一步能改变多少",
        "",
        "|阶段|分叉菜单|方向正确的对数，更新前→后|朝排序目标移动|原先反向时落后中位数|反向时改善中位数|后续局外步数中位数|终局直接系数中位数|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, desc in [
        ("act1", "一幕"),
        ("act2", "二幕"),
        ("act3", "三幕"),
        ("all", "合计"),
    ]:
        t = stability["movement"][key]
        if t["ranked_pairs"]:
            out.append(
                f"|{desc}|{t['menus']}|{t['before_correct']}→{t['after_correct']} / {t['ranked_pairs']}|{t['moved_toward']}|{t['wrong_median_deficit']:.2f}|{t['wrong_median_gain']:+.2f}|{t['median_later_build_steps']:g}|{t['median_terminal_coefficient']:.3f}|"
            )
    out += [
        "",
        "用当轮更新前后的策略分别在相同的入选菜单上算排序差。这里的正确只表示与这批分叉标签同向。末列是局外 GAE 展开式里终局奖励的直接系数 $0.97^m$，$m$ 为母线剩余局外步数。批次标准化、价值估计和未折扣的排序项都会影响实际梯度。[详细结果](results/v9-stability.json)。",
        "",
    ]
    return out


def endpoint(updates):
    dest = Path("results")
    locations = {
        "V8-B": ROOT / "pilot" / "V8-B",
        **{f"V9-{u}": ROOT / f"quick-{u}" / "V9" for u in updates},
    }
    tasks = {
        k: [(r, s, p / f"{r}-{s}.gz") for s in PANEL for r in ROLES]
        for k, p in locations.items()
    }
    stem = dest / "v9-paired"
    stats = report(tasks, stem)
    rows = {
        (r["role"], r["card"]): r
        for r in csv.DictReader(stem.with_suffix(".csv").open())
    }
    same = {}
    log = []
    for i in range(1, max(updates) + 1):
        where = ROOT / "r0" / f"{i - 1:02d}"
        for key in ["V9", "W", "P", "F"] if i == 1 else ["V9"]:
            info = json.loads((where / key / "summary.json").read_text())
            log.append({"update": i, **info})
    (dest / "v9-training.json").write_text(json.dumps(log, indent=2))
    for u in updates:
        for f in ["menus", "audit"]:
            shutil.copyfile(
                ROOT / f"quick-{u}" / f"{f}.json", dest / f"v9-{u}-{f}.json"
            )
        same[f"V9-{u}"] = json.loads((dest / f"v9-{u}-menus.json").read_text())
    text = [
        "## 快速验证",
        "",
        "V9-1 和 V9-4 分别表示主组完成 1 次、4 次更新。只列已完成的评测。战士和猎人各用相同的 48 个独立起点执行贪心策略。社区差距只对同角色所有已列模型都见过至少 10 次、社区见过至少 100 次的牌计算。按提供次数加权。每多一个模型就重算共同覆盖集。",
        "",
        "[逐卡结果](results/v9-paired.csv) · [配对区间](results/v9-paired.json) · [梯度和训练量](results/v9-training.json)",
        "",
        "|角色|策略|社区差距 pp|覆盖率|同菜单改变 / 总数|平均 TV|通关|胜局牌数|跳过率|胜局 S|全部开局 J|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, name in zip(ROLES, ["战士", "猎人"], strict=True):
        st = stats[r]
        for k, v in st["policies"].items():
            g = st["community_gap"]
            skip, n = v["skips"]
            m = same[k][r]["policies"]["V9"] if k in same else None
            change = f"{m['changed']}/{m['menus']}" if m else "—"
            tv = f"{m['tv']:.3%}" if m else "—"
            text.append(
                f"|{name}|{k}|{g[k]['weighted_pp']:.2f}|{g['coverage']:.1%}|{change}|{tv}|{v['wins']}/{v['runs']} ({v['W']:.1%})|{v['size_win']:.2f}|{skip / n:.1%}|{v['S_win']:.3f}|{v['J']:.3f}|"
            )
    text += [
        "",
        "TV 为同一公开菜单上两个动作概率分布的总变差距离。菜单来自冻结的历史策略，和独立开局分开。抓取数按每个奖励菜单中出现过该牌的次数计算，同一菜单重复出现只计一次。",
        "",
        "|卡牌|社区|" + "|".join(locations) + "|",
        "|---|" + "---:|" * (len(locations) + 1),
    ]
    for r in ROLES:
        for c in CARDS[r]:
            text.append(
                "|"
                + NAMES[c]
                + "|"
                + "|".join(counts(rows[r, c], k) for k in ["community", *locations])
                + "|"
            )
    text += [
        "",
        "### 胜局两场 Boss 各自计数后取平均",
        "",
        "|角色|策略|有效入手|连续运转|联动边|每回合有效额外抽牌|12 回合 S|与 V8-B 共同通关数|同胜局 ΔS|同胜局 Δ牌数|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, name in zip(ROLES, ["战士", "猎人"], strict=True):
        for k, v in stats[r]["policies"].items():
            d = v["win_boss_means"]
            text.append(
                f"|{name}|{k}|{d['access']:.2f}|{d['sustain']:.2f}|{d['link']:.2f}|{d['effective_extra_per_turn']:.3f}|{v['S12_win']:.3f}|{v['common_wins']}|{v['common_delta_S']:+.3f}|{v['common_delta_size']:+.2f}|"
            )
    text += [
        "",
        "前三列是原始量。额外抽牌只看前八回合内能追到实际收益的不同实例，按观察回合加权。12 回合 S 按胜局汇总。每个角色 48 局的胜率，一局就能改变 2.08 个百分点。只对独立起点做 2,000 次成对重抽样，区间未包含跨训练种子变异。",
        "",
        "### 训练信号",
        "",
        "|更新|组别|自主动作总数|菜单|全部选项|续局|可排序菜单|排序对|四次均同胜的对|实际排序系数|梯度余弦|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in log:
        t = record["training"]
        rank = record["ranking"]
        grad = record["gradient"]
        cosine = grad["cosine"]
        cos = f"{cosine:.3f}" if cosine is not None else "—"
        text.append(
            f"|{record['update']}|{record['arm']}|{t['available']}|{t['menus']}|{t['options']}|{t['suffixes']}|{rank.get('ranked', 0)}|{rank.get('pairs', 0)}|{rank.get('double_win_4x', 0)}|{grad['coef']:.4f}|{cos}|"
        )
    for u in updates:
        text += [
            "",
            f"第 {u} 次更新的[同菜单分层](results/v9-{u}-menus.json)和[分叉审计](results/v9-{u}-audit.json)。",
        ]
    text += ["", *diagnostics(dest, stats, max(updates))]
    page = Path("V9_RESULTS.md")
    page.write_text(
        page.read_text().split("## 快速验证")[0].rstrip()
        + "\n\n"
        + "\n".join(text).rstrip()
        + "\n"
    )


if __name__ == "__main__":
    endpoint([i for i in [1, 4] if (ROOT / f"quick-{i}" / "complete").exists()])
