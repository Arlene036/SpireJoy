"""Post-training comparison. Named card diagnostics exist only here."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from effect_rules import load_vocab
from pulse_fit import ARMS, EVAL, ROOT, STARTS, SWEEP
from pulse_reward import AXES, REFERENCE, Pulse, measure, norm_styles, raw_styles
from v5_report import CARDS
from v8_collect import BASE
from v9_collect import PARENT, ROLES, digest, read, weights
from vector_pilot import SOURCE
from vector_report import cut, games, matched, paired, panel
from video_rules_audit import check_manifest

STYLES = ("burst_route", "cycle_route", "combo_route")
POLICIES = {"parent": PARENT, "binary": ROOT / "win", "rules": ROOT / "pulse"}


def draw_usage(boss):
    """Proxy for stranded draws. Count disposition by end of the observed turn."""
    pending = {}
    active = 0
    total = 0
    for _, (turn, _, _, e) in boss["events"]:
        if e[0] == "draw":
            total += 1
            pending[e[1]] = turn
        elif e[0] in ("play", "discard", "burn"):
            active += int(pending.pop(e[1], None) == turn)
    return active, total


def play_checks(g, role):
    """Descriptive checks only. Preserve instance IDs within one fight."""
    result = Counter()
    for k in CARDS[role]:
        result[k + "_held"] = int(
            any(c.removesuffix("_CARD") == k for c, _ in g["deck"])
        )
    for boss in g["bosses"].values():
        draws, spent, discards, health = Counter(), Counter(), Counter(), Counter()
        pending, casts, held = set(), Counter(), set()
        for _, (turn, _, _, e) in boss["events"]:
            tag = e[0]
            if tag == "draw":
                pending.discard((turn, e[1]))
                draws[turn] += int(not e[3])
            elif tag == "spend":
                spent[turn] += e[1]
            elif tag == "discard":
                pending.add((turn, e[1]))
            elif tag == "play":
                if e[3] and (turn, e[1]) in pending:
                    discards[turn] += 1
                pending.discard((turn, e[1]))
                key = e[2].removesuffix("_CARD")
                casts[e[1]] += 1
                if key in CARDS[role]:
                    held.add(key)
            elif tag == "hit":
                health[turn] += max(0, e[2] - max(e[3], 0))
        for key in held:
            result[key + "_played"] = 1
        result["discard_auto"] |= int(bool(discards))
        result["repeat_draw_pay"] |= int(
            sum(draws[t] >= 2 and spent[t] > 0 and health[t] > 0 for t in draws) >= 2
        )
        result["repeat_discard_auto"] |= int(len(discards) >= 2)
        result["reused_uid"] |= int(max(casts.values(), default=0) >= 3)
    return result


def menu_budget(role):
    """Offline coverage audit. Compare schedules before reading any outcomes.

    Limit one menu per start on the same fresh natural traces. Each token
    counts equally and renaming all the tokens leaves selected roots intact.
    """
    screens, chosen, eligible = [], [], []
    for s in STARTS:
        g, *forks = read(SWEEP / f"{role}-{s}.gz")
        roots = {a["fork"][0] for a in forks}
        budget = next(len(opts) for _, _, opts, _, idx in g["picks"] if idx in roots)
        current = []
        for _, _, opts, _, idx in g["picks"]:
            types = {v for k, v in opts if k == 17}
            eligible.append(types)
            if len(opts) == budget:
                current.append(types)
            if idx in roots:
                chosen.append(types)
        screens.append(current)
    if len(chosen) != len(STARTS):
        raise ValueError("incomplete sweep")
    all_types = set().union(*eligible)
    plan = schedule(screens)
    planned = [row[i] for row, i in zip(screens, plan, strict=True)]
    return {
        "eligible_types": len(all_types),
        "sampled_types": len(set().union(*chosen)),
        "planned_types": len(set().union(*planned)),
        "menus": len(screens),
        "eligible_menus": len(eligible),
        "budget_matching_menus": sum(map(len, screens)),
    }


def schedule(screens):
    """Deterministic one-menu-per-start coverage proposal, independent of picks."""
    if any(not row for row in screens):
        raise ValueError("empty start")
    order = sorted(range(len(screens)), key=lambda r: len(screens[r]))
    candidates = []
    for shift in range(max(1, len(order))):
        rotated = order[shift:] + order[:shift]
        candidates.append(_cover(screens, rotated))
        candidates.append(_cover(screens, rotated[::-1]))
    return max(candidates, key=lambda pair: pair[0])[1]


def _cover(screens, order):
    selected = [0] * len(screens)
    counts = Counter()
    for r in order:
        row = screens[r]
        gains = [sum(counts[t] == 0 for t in menu) for menu in row]
        selected[r] = gains.index(max(gains))
        counts.update(row[selected[r]])
    while True:
        changed = False
        for r, row in enumerate(screens):
            old = selected[r]
            counts.subtract(row[old])
            gains = [sum(counts[t] == 0 for t in menu) for menu in row]
            if max(gains) > gains[old]:
                selected[r] = gains.index(max(gains))
                changed = True
            counts.update(row[selected[r]])
        if not changed:
            return sum(v > 0 for v in counts.values()), selected


def assess(role, folder, starts):
    rule = Pulse(role)
    pilot_rows, meta = panel(folder, role, cut(role), starts=starts)
    meta["old_score"] = {
        "high": meta.pop("proxy_high"),
        "J": meta.pop("J_per_start"),
        "S": meta["win_means"]["J"] if meta["wins"] else None,
    }
    meta.pop("mean_reward")
    checks = Counter()
    rows = []
    for old, g in zip(pilot_rows, games(folder, role, starts), strict=True):
        x = measure(g)
        j = rule.score(x) if x else 0.0
        r = {
            "win": old["win"],
            "size": old["size"],
            "J": j,
            "high": int(bool(x) and j >= rule.reference["cut"]),
        }
        if x:
            checks.update(play_checks(g, role))
            r.update(x)
            styles = norm_styles(raw_styles(x), rule.reference["knots"])
            r.update(zip(STYLES, styles, strict=True))
            r["strongest"] = STYLES[int(np.argmax(styles))]
            active, total = map(
                sum, zip(*(draw_usage(b) for b in g["bosses"].values()), strict=True)
            )
            r["unused_draw"] = 1 - active / total if total else None
        rows.append(r)
    wins = [r for r in rows if r["win"]]
    dims = ("size", "J", *AXES, *STYLES)
    meta.update(
        win_checks=dict(checks),
        proxy_high=sum(r["high"] for r in rows),
        J_per_start=mean(r["J"] for r in rows),
        mean_reward=mean(0.2 * r["win"] + 0.8 * r["J"] for r in rows),
        win_means={k: mean(w[k] for w in wins) for k in dims} if wins else None,
        styles=dict(Counter(w["strongest"] for w in wins)),
    )
    visible = [w["unused_draw"] for w in wins if w["unused_draw"] is not None]
    meta["unused_draw"] = mean(visible) if visible else None
    return rows, meta


def strata(role, rows, nets):
    from v8_fork_replay import DISCARD_EXAMPLES, N

    v = load_vocab()
    prior = nets["parent"].prior.numpy()
    energy, draw = (N.C.PRIOR_COLUMNS.index(a) for a in ("ENERGY", "DRAW"))
    stats = {}
    for r in rows:
        ids = r["cat"][:, N.C.XC["X_ID_MAIN"]]
        relics = {v[i][1] for i in ids[r["sec"] == N.C.SEC["RELIC"]]}
        deck = Counter()
        for j in np.flatnonzero(r["sec"] == N.C.SEC["DECK"]):
            deck[ids[j]] += round(float(r["cont"][j, N.C.SCTX_C["COUNT"]]) * 5)
        opts = {i: k for i, (kind, k) in enumerate(r["opts"]) if kind == 17}
        if not opts:
            continue
        names = {i: v[k][1].removesuffix("_CARD") for i, k in opts.items()}

        def record(tag, indices, r=r):
            if not indices:
                return
            c = stats.setdefault(tag, Counter())
            c["offers"] += 1
            for actor in nets:
                c[actor] += int(r[actor] in indices)
                c[actor + "_mass"] += float(sum(r[actor + "_p"][i] for i in indices))

        record(
            "skip_act_" + str(r["act"]),
            [i for i, (kind, _) in enumerate(r["opts"]) if kind == 18],
        )
        draws = sum(n for k, n in deck.items() if prior[k, draw] > 0)
        record(
            "energy_draw_" + ("high" if draws >= 0.15 * sum(deck.values()) else "low"),
            [i for i, k in opts.items() if prior[k, energy] > 0],
        )
        for key in CARDS[role]:
            record(key, [i for i, k in names.items() if k == key])
        if role == "Silent":
            support = sum(
                n
                for k, n in deck.items()
                if v[k][1].removesuffix("_CARD") in DISCARD_EXAMPLES
            )
            record(
                "planner_discard_" + ("2plus" if support >= 2 else "0to1"),
                [i for i, k in names.items() if k == "MASTER_PLANNER"],
            )
            record(
                "poison_skull_" + str(int("SNECKO_SKULL" in relics)),
                [i for i, k in names.items() if k in {"ENVENOM", "CORROSIVE_WAVE"}],
            )
    return stats


def coverage(role, source=SWEEP):
    v = load_vocab()
    freq = Counter()
    seen = Counter()
    offers = Counter()
    acts = Counter()
    menus = 0
    for s in STARTS if source == SWEEP else range(96400000, 96400008):
        natural, *branches = read(source / f"{role}-{s}.gz")
        roots = {b["fork"][0] for b in branches}
        for act, _, options, _, idx in natural["picks"]:
            offered = {
                v[token][1].removesuffix("_CARD")
                for kind, token in options
                if kind == 17
            }
            offers.update(offered)
            if idx in roots:
                acts[str(act)] += 1
                menus += 1
                seen.update(offered)
                freq.update(kind for kind, _ in options)
    return {
        "menus": menus,
        "acts": acts,
        "options": sum(freq.values()),
        "distinct_cards": len(seen),
        "tracked": {k: [offers[k], seen[k]] for k in CARDS[role]},
    }


def conditional(control, pulse):
    """Paired resampling with a separate win denominator in each arm."""
    a, b = (np.array([[r["win"], r["high"]] for r in x]) for x in (control, pulse))
    if a.shape != b.shape or min(a[:, 0].sum(), b[:, 0].sum()) == 0:
        return None
    ix = np.random.default_rng(96721).integers(len(a), size=(5000, len(a)))
    ar = a[ix].sum(1)
    br = b[ix].sum(1)
    ok = (ar[:, 0] > 0) & (br[:, 0] > 0)
    dif = br[ok, 1] / br[ok, 0] - ar[ok, 1] / ar[ok, 0]
    return {
        "delta": float(b[:, 1].sum() / b[:, 0].sum() - a[:, 1].sum() / a[:, 0].sum()),
        "interval": np.quantile(dif, [0.025, 0.975]).tolist(),
        "valid": int(ok.sum()),
    }


def consistency(role):
    """Inspect within-win order on the earlier four-repeat menus, after training."""
    from itertools import combinations

    from vector_pilot import TASTE, inputs
    from vector_report import repeat_check

    results = Counter()
    rule = Pulse(role)
    for who, _, file in inputs():
        if who != role:
            continue
        _, *branches = read(file)
        groups = {}
        for b in branches:
            idx, _, repeat, choice, n = b["fork"]
            groups.setdefault(idx, np.full((n, 4, 2), np.nan))[choice, repeat] = (
                [TASTE.target(b), rule.target(b)] if b["won"] else [-1, -1]
            )
        for grid in groups.values():
            if not np.isfinite(grid).all():
                raise ValueError("incomplete repeats")
            for a, b in combinations([x for x in grid if (x >= 0).all()], 2):
                results["pairs"] += 1
                for i, key in enumerate(("pilot", "pulse")):
                    credit = repeat_check((a - b)[:, i])
                    if credit is not None:
                        results[key + "_trials"] += 1
                        results[key + "_correct"] += credit
    return dict(results)


def report():
    refs = json.loads(Path("results/vector-pilot.json").read_text())
    result = {
        "knots_sha256": digest(REFERENCE),
        "start": EVAL.start,
        "count": len(EVAL),
        "training": {},
        "eval": {},
        "roles": {},
    }
    for name, alpha in ARMS.items():
        path = ROOT / name
        m = json.loads((path / "summary.json").read_text())
        if (
            m["alpha"] != alpha
            or m["reference"] != digest(REFERENCE)
            or m["smoke"]
            or m["actors"] != [digest(p) for p in weights(path)]
            or m["arm"] != name
        ):
            raise ValueError("wrong checkpoint")
        result["training"][name] = m
    if result["training"]["win"]["training"] != result["training"]["pulse"]["training"]:
        raise ValueError("unequal data")
    folders = {k: ROOT / ("eval-" + k) for k in (*ARMS, "instinct")}
    for name, path in folders.items():
        manifest = check_manifest(path, "eval", EVAL)
        if manifest[1:] != (
            [digest(BASE)] * 2
            if name == "instinct"
            else result["training"][name]["actors"]
        ):
            raise ValueError("wrong eval policy")
        result["eval"][name] = manifest
    if len({m[0] for m in result["eval"].values()}) != 1:
        raise ValueError("different simulators")
    fixed = matched(policies=POLICIES, observe=strata)
    for role in ROLES:
        data = {name: assess(role, path, EVAL) for name, path in folders.items()}
        result["roles"][role] = {
            "community": refs["roles"][role]["community"],
            "threshold": Pulse(role).reference["cut"],
            "policies": {n: p for n, (_, p) in data.items()},
            "comparisons": {
                key: paired(data[key][0], data["pulse"][0], dimensions=AXES)
                for key in ("win", "instinct")
            },
            "conditional": {
                k: conditional(data[k][0], data["pulse"][0])
                for k in ("win", "instinct")
            },
            "repeat_diagnostic": consistency(role),
            "fixed": fixed[role],
            "sweep": coverage(role),
            "coverage_audit": menu_budget(role),
            "initial": coverage(role, SOURCE),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
