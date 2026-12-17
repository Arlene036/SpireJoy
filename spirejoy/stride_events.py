"""Anonymous, observed resource use. No victory, scores, card identity or HP rewards."""

from collections import Counter

import numpy as np

from cascade_reward import transfers
from v9_score import Lots, finish_play, raw

# The last two are independent diagnostics, never auxiliary training labels.
AXES = ("resupply", "energy", "generation", "exhaust", "combined", "later")
N_TARGETS = 4


def evidence(battle):
    """Count distinct productive events, never damage packets or raw actions.

    A payment can be spent block. Each play's ancestors are copied at its
    start so a later burn cannot retroactively change an earlier output.
    """
    events = battle["events"]
    turns = max(1, max(t for _, (t, *_) in events))
    graph = raw(battle, k=turns, detail=True)
    _, refreshed = transfers(events, graph)
    active = []
    turn = None
    paths = {}
    made = {}
    arrived = {}
    later = set()
    links = [set() for _ in AXES]
    ledger = {}
    for i, node, value in graph["ledger"]:
        if value > 0:
            ledger.setdefault(i, []).append(node)
    for i, (t, en, _, e) in events:
        if t != turn:
            turn = t
            bank = Lots()
            paid = set()
            stopped = t == 0
        tag = e[0]
        if tag == "enemy":
            stopped = True
        if tag == "finish":
            finish_play(active, graph["nodes"], e[1])
        elif tag == "draw":
            arrived[e[1]] = t
            made.pop(e[1], None)
        elif tag in ("discard", "burn", "gen"):
            arrived.pop(e[1], None)
            made.pop(e[1], None)
            if tag == "gen" and e[4] and e[3] == "hand" and active:
                made[e[1]] = t
        elif tag == "play":
            active.append(i)
            parents = graph["parents"][i]
            path = set()
            if not stopped:
                for p in parents:
                    if events[p][1][0] == t:
                        path.update(paths[p])
                if i in refreshed:
                    path.add((0, i))
                if not e[3] and paid.intersection(parents):
                    path.add((1, i))
                if made.get(e[1]) == t:
                    path.add((2, i))
                if e[1] in arrived and arrived[e[1]] < t:
                    later.add(i)
            if not e[3]:
                paid.clear()
            made.pop(e[1], None)
            arrived.pop(e[1], None)
            paths[i] = path
        if t == 0:
            continue
        source = active[-1] if active and events[active[-1]][1][0] == t else None
        if not stopped:
            if tag == "gain":
                bank.gain(e[1], en, source)
            if tag == "spend":
                paid.update(n for n, _ in bank.use(e[1], en))
            if tag == "burn" and source is not None and graph["nodes"][source] != e[1]:
                paths[source].add((3, source))
        # Accept block spent on an incoming hit, even after a move starts.
        for node in ledger.get(i, ()):
            if events[node][1][0] != t or (stopped and tag != "incoming"):
                continue
            for axis, j in paths[node]:
                links[axis].add(j)
            if len({axis for axis, _ in paths[node]}) >= 2:
                links[4].add(node)
            if node in later:
                links[5].add(node)
    return np.array(list(map(len, links)), float), turns


def scores(battle):
    counts, turns = evidence(battle)
    return np.sqrt(counts / (turns + counts))


def windows(children, n_streams):
    """Keep a common length per menu. Every stream and action must be present."""
    by_root = {}
    for g in children:
        root, act, rep, a, n = g["fork"]
        if not (1 <= act <= 3 and 0 <= rep < n_streams and 0 <= a < n):
            raise ValueError("unexpected index")
        table = by_root.setdefault(root, [[None] * n for _ in range(n_streams)])
        if len(table[rep]) != n or table[rep][a] is not None:
            raise ValueError("invalid branch")
        table[rep][a] = g["suffix"][:3]
    for root, grid in by_root.items():
        if any(v is None for r in grid for v in r):
            raise ValueError("missing branch")
        length = min(len(v) for r in grid for v in r)
        if length == 0:
            yield root, None
            continue
        yield (
            root,
            np.array([[[scores(b) for b in v[:length]] for v in r] for r in grid]),
        )


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def reliability(boards, ids):
    """Equal menus, clustered 95% percentile intervals. Center within each stream."""
    if len(boards) != len(ids) or len(set(ids)) < 2:
        raise ValueError("not enough openings")
    stats = []
    for x in boards:
        m, n, d = x.shape
        if m < 2 or n < 2 or not np.isfinite(x).all():
            raise ValueError("incomplete pairing")
        y = centered(x)
        stats.append(
            [np.mean(y**2, (0, 1)), np.mean(y * (y.sum(0) - y), (0, 1)) / (m - 1)]
        )
    moments = np.array(stats)
    unique = np.unique(ids)
    groups = np.stack([moments[np.array(ids) == s].sum(0) for s in unique])
    rng = np.random.default_rng(98007)
    freq = rng.multinomial(len(unique), np.ones(len(unique)) / len(unique), 5000)
    sims = np.einsum("bi,ijk->bjk", freq, groups)
    out = []
    for j in range(d):
        a, b = moments[:, :, j].mean(0)
        den, num = sims[:, :, j].T
        ok = den > 0
        out.append(
            {
                "menus": len(boards),
                "openings": len(unique),
                "valid": int(ok.sum()),
                "variance": float(a),
                "cross": float(b),
                "ratio": float(b / a) if a else None,
                "ci": np.quantile(num[ok] / den[ok], [0.025, 0.975]).tolist()
                if ok.any()
                else None,
            }
        )
    return out


def panel(paths):
    from delta_data import returns
    from duet_reward import Duet
    from v9_collect import read

    groups = []
    near = []
    terminal = []
    first = []
    counts = Counter()
    role = None
    for k, s, path in paths:
        if role is None:
            role = k
            rule = Duet(k)
        if k != role:
            raise ValueError("one role per panel")
        _, *children = read(path)
        for i, board in windows(children, 4):
            counts["menus"] += 1
            if board is None or board.shape[1] < 2:
                continue
            m, n, h, _ = board.shape
            counts[f"horizon_{h}"] += 1
            term = np.full((m, n, 3), np.nan)
            for g in children:
                idx, _, r, a, _ = g["fork"]
                if idx != i:
                    continue
                p = rule.base.target(g)
                term[r, a] = (
                    g["won"],
                    returns([g["won"], p, rule.target(g)], False),
                    float(p >= rule.base.reference["cut"]),
                )
            groups.append(s)
            first.append(board[:, :, 0])
            near.append(board.mean(axis=2))
            terminal.append(term)
    from delta_audit import mix

    gains = []
    for x, y in zip(near, terminal, strict=True):
        gain = []
        for j in range(4):
            value = np.delete(x, j, axis=0)[:, :, :N_TARGETS].mean((0, 2))
            gain.append(
                (mix(value) - 1 / len(value))
                @ np.column_stack([x[j, :, :N_TARGETS].mean(1), y[j]])
            )
        gains.append(np.mean(gain, 0))
    return {
        "counts": counts,
        "one": dict(zip(AXES, reliability(first, groups), strict=True)),
        "three": dict(zip(AXES, reliability(near, groups), strict=True)),
        "terminal": dict(
            zip(("win", "reward", "high"), reliability(terminal, groups), strict=True)
        ),
        "gains": dict(
            zip(
                ("short", "win", "reward", "high"),
                np.mean(gains, 0).tolist(),
                strict=True,
            )
        ),
    }


if __name__ == "__main__":
    import json

    from delta_collect import FRESH, verify
    from delta_collect import ROOT as OLD
    from stride_collect import ROOT
    from v9_collect import ROLES

    verify()
    summary = {}
    for k in ROLES:
        a = panel([(k, s, OLD / "train" / f"{k}-{s}.gz") for s in FRESH])
        summary[k] = a
        print(k, a["counts"], a["gains"], flush=True)
    (ROOT / "signals.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
