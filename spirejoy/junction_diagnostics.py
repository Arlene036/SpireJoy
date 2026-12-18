"""Post-fit diagnostics. No policy optimization and no name-based selection."""

import json
from collections import Counter, defaultdict
from itertools import islice

import numpy as np

from junction_collect import ROOT
from junction_data import CHECK, load
from junction_trial import POLICIES, weights
from relay_cache import paths
from v9_collect import ROLES, digest
from v9_data import decode


def compare(traces):
    """Recheck pairwise signs on one reserved stream per menu, menu-weighted."""
    stats = Counter()
    values = defaultdict(list)
    for train, check in traces:
        a, b = np.asarray(train), np.asarray(check)
        n = a.shape[1]
        if a.shape != (3, n, 4) or b.shape != (1, n, 4) or n < 2:
            raise ValueError("incorrect stream split")
        stats.update(
            menus=1,
            actions=n,
            train_wins=int(a[:, :, 0].sum()),
            train_all_won=int((a[:, :, 0].sum(axis=1) == n).sum()),
            train_none_won=int((a[:, :, 0].sum(axis=1) == 0).sum()),
            train_multiple_routes=int((a[:, :, 0].sum(axis=0) > 0).sum() >= 2),
            test_wins=int(b[:, :, 0].sum()),
        )
        left, right = np.triu_indices(n, 1)
        winmask = (b[0, left, 0] * b[0, right, 0]) > 0
        if winmask.any():
            stats["multiple_wins"] += 1
        seen = (a[:, left, 0] * a[:, right, 0]) > 0
        stats["joint_win_comparisons"] += int(seen.sum())
        stats["total_comparisons"] += int(seen.size)
        # A ranking inferred only from simultaneous wins in the three streams.
        # Look at differences on the held-out stream ONLY when both win again.
        useful = (seen.sum(axis=0) >= 1) & winmask
        diff = ((a[:, left, 1] - a[:, right, 1]) * seen).sum(axis=0)
        reference = b[0, left, 1] - b[0, right, 1]
        good = useful & (diff != 0) & (reference != 0)
        if good.any():
            sign = diff[good] * reference[good] > 0
            stats.update(joint_test_pairs=len(sign), joint_correct=int(sign.sum()))
            values["joint_accuracy"].append(float(sign.mean()))
        for col, key in ((0, "win"), (1, "reward")):
            delta = a[:, left, col].mean(0) - a[:, right, col].mean(0)
            select = delta != 0
            if select.any():
                gap = np.sign(delta[select]) * (
                    b[0, left[select], col] - b[0, right[select], col]
                )
                values[key + "_gap_train"].append(float(abs(delta[select]).mean()))
                values[key + "_gap_test"].append(float(gap.mean()))
    return {
        "counts": dict(stats),
        "averages": {
            k: {"menus": len(v), "mean": float(np.mean(v))} for k, v in values.items()
        },
    }


def choice(scores, boards):
    """Simulate picking once. All actions then use the same parent continuation."""
    k = np.asarray([int(np.argmax(z)) for z in scores])
    if len(k) != len(boards):
        raise ValueError("unmatched predictions")
    out = {}
    for j, label in enumerate(("train", "test")):
        vals = np.array(
            [b[j][:, a, :].mean(axis=0) for b, a in zip(boards, k, strict=True)]
        )
        out[label] = dict(
            zip(
                ("win", "reward", "score", "high"),
                vals.mean(axis=0).tolist(),
                strict=True,
            )
        )
    return out


def forecast(rows, keys):
    import torch

    from replica_probe import scores
    from v8_model import read_policy

    torch.set_num_threads(2)
    return {key: scores(read_policy(weights(key)[-1])[0].eval(), rows) for key in keys}


def opportunity(predictions, boards):
    """Where is the parent slow to change its top action? Descriptive only.

    Use the first three streams to identify a challenger to the parent's
    favorite. Test its sign on stream four. Choices are never reranked online.
    """
    from junction_loss import contrasts

    out = {}
    for j, key in enumerate(("win", "reward")):
        exposed = Counter()
        models = {k: Counter() for k in predictions}
        gaps = []
        for i, (a, b) in enumerate(boards):
            z = np.asarray(predictions["parent"][i]) / 2.5
            p = np.exp(z - z.max())
            p = p / p.sum()
            f = int(np.argmax(z))
            skill = contrasts(a[:, :, j]).mean(axis=1)
            rare = p < 0.05
            exposed.update(
                menus=1,
                options=len(z),
                rare=int(rare.sum()),
                rare_winners=int(((a[:, :, 0] > 0).any(axis=0) & rare).sum()),
                rare_winners_reserved=int((b[0, :, 0] * rare).sum()),
            )
            # A single strongest challenger, breaking a tie by option order.
            # Ties with the favorite are not counted as an improvement.
            t = int(np.argmax(skill))
            if skill[t] - skill[f] <= 1e-9:
                continue
            gap = float(z[f] - z[t])
            gaps.append(gap)
            left, right = b[0, t, j], b[0, f, j]
            exposed.update(
                challenges=1,
                rare_challenges=int(rare[t]),
                reserved_better=int(left > right),
                reserved_worse=int(left < right),
                reserved_tie=int(left == right),
            )
            for k, score in predictions.items():
                zz = np.asarray(score[i]) / 2.5
                now = zz[f] - zz[t]
                models[k].update(
                    closed_some=int(now < gap - 1e-7),
                    picked=int(np.argmax(zz) == t),
                    switched=int(np.argmax(zz) != f),
                    sum_closed=float(gap - now),
                )
        out[key] = {
            "counts": dict(exposed),
            "models": {k: dict(v) for k, v in models.items()},
            "mean_gap": float(np.mean(gaps)) if gaps else None,
        }
    return out


def reserved():
    x, y = load(), load(check=True)
    inputs = []
    boards = []
    roles = []
    for m, c in zip(x, y, strict=True):
        a, b = m.pop("outcomes"), c.pop("outcomes")
        if m != c:
            raise ValueError("mismatched confirmation")
        role, s = m["key"].split("-")
        logs, _ = paths("binary", role, int(s))
        row = next(islice(decode(logs[1]), m["idx"], None))
        if row["index"] != m["idx"] or row["dtype"] != 10 or row["n_classes"] != m["n"]:
            raise ValueError("changed public menu")
        inputs.append(row)
        boards.append((np.asarray(a), np.asarray(b)))
        roles.append(role)
    preds = forecast(inputs, ["parent", *POLICIES[1:]])
    error = max(
        float(np.max(np.abs(np.asarray(z) / 2.5 - r["logits"])))
        for z, r in zip(preds["parent"], inputs, strict=True)
    )
    if error > 0.003:
        raise ValueError("bad reference action scores")
    out = {"source": digest(CHECK), "error": error, "groups": {}}
    for group in (*ROLES, "both"):
        indices = [i for i, r in enumerate(roles) if group in (r, "both")]
        board = [boards[i] for i in indices]
        data = compare(board)
        data["predictions"] = {
            tag: choice([v[i] for i in indices], board) for tag, v in preds.items()
        }
        data["opportunity"] = opportunity(
            {k: [v[i] for i in indices] for k, v in preds.items()}, board
        )
        out["groups"][group] = data
    return out


def fixed(*, other=None):
    """Different weights select from the same post-training Act III menu."""
    from v9_collect import read
    from weave_forks import SAMPLE, folder, identity, verify
    from weave_review import entry, screens

    inputs, cases = [], []
    for source in ("binary", "weave"):
        files = weights(source)
        if json.loads((folder(source) / "config.json").read_text()) != identity(files):
            raise ValueError("incorrect branch inventory")
        for role in ROLES:
            for s in SAMPLE:
                example = entry(source, role, s)
                if example is None:
                    continue
                path = screens(source) / f"{role}-{s}.bin"
                games = read(folder(source) / path.with_suffix(".gz").name)
                row = games[0]["picks"].index(verify(games))
                x = next(islice(decode(path), row, None))
                inputs.append(x)
                cases.append(example)
    preds = forecast(inputs, POLICIES)
    if other is not None:
        extra = other(inputs)
        if preds.keys() & extra.keys():
            raise ValueError("duplicate policy label")
        preds.update(extra)
    tables = {src: {tag: Counter() for tag in preds} for src in ("binary", "weave")}
    for j, m in enumerate(cases):
        src = m["policy"]
        target = m["results"]
        m["by_model"] = {tag: int(np.argmax(z[j])) for tag, z in preds.items()}
        if m["by_model"][src] != m["chosen"]:
            raise ValueError("unable to reproduce original choice")
        mixed = all(r["won"] for r in target) and len({r["high"] for r in target}) > 1
        for tag, a in m["by_model"].items():
            t = tables[src][tag]
            t.update(
                menus=1,
                win=int(target[a]["won"]),
                high=int(target[a]["high"]),
                changed=int(a != m["chosen"]),
                mixed=int(mixed),
                mixed_high=int(mixed and target[a]["high"]),
            )
    return tables, cases


def page(cases, *, root=ROOT, extra=None, title="JUNCTION", fixed_only=False):
    from pathlib import Path

    from junction_trial import NAMES

    names = {("junction" if k == "rules" else k): v for k, v in NAMES.items()}
    if extra:
        names.update(extra)
    template = Path("weave_review.html").read_text()
    for a, b in [
        ("SPIREJOY　 /　 WEAVE", "SPIREJOY　 /　 " + title),
        ("第三幕分叉复盘", "抓牌分叉复盘"),
        ("A10　·　第三幕", "A10　·　分叉复盘"),
        (
            "'option','开局 '+m.slot",
            "'option',(m.act?'分歧 · 第 '+m.act+' 幕':'固定 · 第 3 幕')+' · 开局 '+m.slot+' · '+m.floor+' 层'",
        ),
        (
            "先看抓牌前的牌组与遗物。",
            "各模型按相同的第三幕局面选择。先看抓牌前的牌组与遗物。"
            if fixed_only
            else "「分歧」列出两种分叉模型选择不同的抓牌局面。「固定」列出按顺序抽取的第三幕局面。先看抓牌前的牌组与遗物。",
        ),
        (
            "展示实际遇到的首个可跳过的第三幕纯抓牌菜单。",
            "展示实际遇到的首个可跳过的第三幕纯抓牌菜单。"
            if fixed_only
            else "覆盖全部分歧和每局首个可跳过的第三幕纯抓牌菜单。两个集合可能重叠。",
        ),
        ("选择复盘局面", "选择续局执行策略与复盘局面"),
        ('<select id="tag"', '<span class="label">续局模型</span><select id="tag"'),
        (
            '<div id="metrics"></div>',
            '<div class="chips" id="compare"></div><div id="metrics"></div>',
        ),
        (
            "const title={",
            "const names=" + json.dumps(names, ensure_ascii=False) + "\nconst title={",
        ),
        (
            "  const box=el('metrics')",
            """  const compare=el('compare')
  compare.replaceChildren()
  for(const [tag,idx] of Object.entries(m.by_model)){
      add(compare,'span',names[tag]+'　'+m.options[idx],'chip')
  }
  const box=el('metrics')""",
        ),
        ("模型选择　", "续局模型首选　"),
        ("模型首选')", "本局原选')"),
        (
            "每种策略各取前",
            "上方模型在同一菜单各选一次。后续行动由选择框里的续局模型执行。每种续局策略各取前",
        ),
        (
            "__CASES__",
            json.dumps(
                cases, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).replace("<", "\\u003c"),
        ),
    ]:
        if template.count(a) != 1:
            raise ValueError(a)
        template = template.replace(a, b)
    (root / "forks.html").write_text(template)


if __name__ == "__main__":
    from junction_switch import conflicts

    r = reserved()
    f, examples = fixed()
    proof, extra = conflicts(forecast)
    page(extra + examples)
    (ROOT / "audit.json").write_text(
        json.dumps(
            {
                "reserved": r,
                "fixed_endings": f,
                "disagreements": proof,
                "actors": {k: digest(weights(k)[-1]) for k in POLICIES},
            },
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    print("reviewed", len(examples), r["groups"]["both"]["counts"], flush=True)
