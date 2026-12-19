"""Render a local, inspectable review from the two sealed diagnostic records."""

import json
from hashlib import sha256
from pathlib import Path
from statistics import mean


def table(columns, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [line(columns.split()), line(["---"] * len(columns.split())), *map(line, rows)]
    )


def render(data, check):
    if sha256(data).hexdigest() != check["plan"]["selection"]:
        raise ValueError("the original menus differ from the retest selection")
    menus = json.loads(data)
    counts = check["totals"]
    n = check["plan"]["streams"]
    summary = []
    details = []
    for x, y in zip(menus, check["records"], strict=True):
        if any(x[k] != y[k] for k in ("seed", "hero", "menu")) or x["pairs"] != [
            p[:2] for p in y["pairs"]
        ]:
            raise ValueError("retest pairs do not match the selected menu")
        hero = {"Ironclad": "战士", "Silent": "猎人"}[x["hero"]]
        ref = f"{hero} {x['seed']} · 第 {x['floor']} 层 · {sum(x['deck'].values())} 张"
        for i, j, k in y["pairs"]:
            summary.append(
                [
                    ref,
                    x["offers"][i],
                    x["offers"][j],
                    f"{k['old_margin']:+.3f}",
                    f"{-k['new_margin']:+.3f}",
                    f"{k['both']}/{n}",
                    "是" if k["confirmed"] else "否",
                ]
            )
        deck = "、".join(f"{c} ×{m}" if m > 1 else c for c, m in x["deck"].items())
        details.extend(
            [f"## {ref}", f"牌组　{deck}", "遗物　" + "、".join(x["relics"])]
        )
        rows = []
        for index, label in enumerate(x["offers"]):
            values = [
                f"{mean(row[index] for row in scores[arm]):.3f}"
                for scores in (x["reward"], y["pay"])
                for arm in ("stale", "guide")
            ]
            rows.append([label, f"{x['support'][index]:.3f}", *values])
        details.append(table("选项 图谱支持 初测旧塔 初测新塔 复测旧塔 复测新塔", rows))
    if (
        len(summary) != counts["pairs"]
        or sum(r[-1] == "是" for r in summary) != counts["confirmed"]
    ):
        raise ValueError("unexpected number of reversals")
    return (
        "\n\n".join(
            [
                "# 换随机流后，哪些选项的排序反转仍然成立",
                f"最初两条流均出现反转的 {len(menus)} 手，共 {len(summary)} 对。每手全部合法动作分别交给旧塔和新塔，各用 {n} 条新策略随机流，共 {counts['branches']} 条续打。保持开局和地图不变。复测只用于检查。",
                f"旧塔初测偏向 A，新塔初测偏向 B。下表均按复测终局回报 A 减 B 计算。旧塔为正且新塔为负算复现，共 {counts['confirmed']}/{len(summary)} 对。同时一列统计在同一条新流上两边均保留原方向的次数。多对动作共享菜单，方向复现也不代表差异显著。",
                table("局面 A B 旧塔A−B 新塔A−B 同时 复现", summary),
                "各手表中四列回报是两条初测流及独立复测流的均值。图谱支持列只描述结构匹配，逐流原始回报见 flips.json 和 confirmation.json。",
                *details,
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    root = Path("runs/g18")
    text = render(
        (root / "flips.json").read_bytes(),
        json.loads((root / "confirmation.json").read_text()),
    )
    (root / "confirmation.md").write_text(text)
