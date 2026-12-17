"""Offline inspection of all sampled menus. Generated pages stay on the local machine."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from effect_rules import load_vocab
from v2_blind import entity
from v9_blind import display
from v9_collect import ROLES, read
from v9_data import decode, pairs
from v91_audit import card, detailed, tables, write
from v91_collect import OUT, history, offered


def show_run(g, name, value):
    info = display(dict(g, picks=[]), [], None)
    later = [
        [f, entity(k) if kind == 17 else "跳过" if kind == 18 else "其他操作"]
        for _, f, opts, c, _ in g["picks"]
        for kind, k in [opts[c]]
    ]
    return {
        "won": g["won"],
        "floor": g["floor"],
        "value": round(float(value), 4),
        "later": later,
        "removals": g["removals"],
        "retained": any(k.removesuffix("_CARD") == name for k, _ in g["deck"]),
        "deck": info["deck"],
        "bosses": info["bosses"],
        **detailed(g, name),
    }


def menus(r, s):
    path = OUT / "train" / f"{r}-{s}.gz"
    g = read(OUT / "census" / path.name)[0]
    rows = [
        row
        for row in decode(path.with_suffix(".bin"))
        if row["index"] < g["end"] and row["dtype"] == 10
    ]
    if [row["index"] for row in rows] != [i for _, _, _, _, i in g["picks"]]:
        raise ValueError("missing menu row")
    info = display(g, rows, None)
    return {
        m[4]: (story, m[2]) for m, story in zip(g["picks"], info["menus"], strict=True)
    }


def render():
    ids = load_vocab()
    prior = history()
    index = {}
    out = []
    detail = {}
    for role in ROLES:
        path = OUT / f"details-{role}.json"
        if path.exists():
            detail.update(json.loads(path.read_text()))
    coverage = defaultdict(set)
    report = {
        tag: defaultdict(lambda: defaultdict(Counter))
        for tag in ("train", "probe", "confirm")
    }
    groups = [
        "train",
        "confirm",
        *[f"probe-{i}" for i in range(int((OUT / "probe.complete").read_text()))],
    ]
    original = {}
    for group in groups:
        source = group.split("-")[0]
        for (r, s, i), (grid, choices) in tables(OUT / group).items():
            if (r, s) not in index:
                index[r, s] = menus(r, s)
            record, opts = index[r, s][i]
            act, floor, labels, natural, before, relics = record
            key = (r, s, i)
            if source == "confirm":
                if key not in original or "confirm" in original[key]:
                    raise ValueError("unmatched confirmation")
            else:
                if key in coverage["menus"]:
                    raise ValueError("duplicated intervention")
                coverage["menus"].add(key)
                coverage[r].update(offered(opts))
            rank = pairs(grid, 0.8)
            actions = []
            for j, ((kind, k), runs) in enumerate(zip(opts, choices, strict=True)):
                name = card(ids, k) if kind == 17 else None
                row = [
                    show_run(g, name, v)
                    for g, v in zip(runs, grid[:, j, 1], strict=True)
                ]
                audit = detail.get(f"{group}-{r}-{s}-{i}-{j}")
                if audit:
                    for x, obs in zip(row, audit, strict=True):
                        x["audit"] = obs
                actions.append(
                    {
                        "card": labels[j],
                        "unseen": bool(name and prior[r][k] == 0),
                        "runs": row,
                    }
                )
                if name:
                    c = report[source][r][name]
                    c["options"] += 1
                    c["branches"] += len(row)
                    c["won"] += sum(x["won"] for x in row)
                    c["terminal_same_name"] += sum(x["retained"] for x in row)
                    for event in ("draws", "discards", "casts"):
                        c[event] += sum(x[event] for x in row)
                    c["unused_perfect"] += sum(
                        x["value"] == 1 and not x["casts"] for x in row
                    )
                    c["matched_play"] += sum(x["casts"] > 0 for x in row)
                    c["after_discard_auto"] += sum(x["auto_after"] for x in row)
                    c["positive"] += sum(a == j for a, _ in rank)
                    c["negative"] += sum(b == j for _, b in rank)
            if source == "confirm":
                original[key]["confirm"] = actions
                continue
            out.append(
                {
                    "role": r,
                    "source": source,
                    "act": act,
                    "floor": floor,
                    "natural": natural,
                    "before": before,
                    "relics": relics,
                    "actions": actions,
                }
            )
            if source == "train":
                original[key] = out[-1]
    scheduled = json.loads((OUT / "schedule.json").read_text())
    for r in prior:
        if len(coverage[r] - set(prior[r])) != scheduled[r]["untried_available"]:
            raise ValueError("incomplete follow-up")
    payload = json.dumps(out, ensure_ascii=False).replace("</", "<\\/")
    page = Path("v91_cases.tpl").read_text().replace("__DATA__", payload)
    (OUT / "cases.html").write_text(page)
    write("interventions", report)
    print("local menu records", len(out))


if __name__ == "__main__":
    render()
