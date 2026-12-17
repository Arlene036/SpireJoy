"""One fixed sample of public decisions for all objectives.

Legacy prefixes used a different policy. Only their post-fork actions can
enter PPO. Newly generated natural trajectories use the initial actor too.
"""

import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from soft_fit import check
from switch_collect import ROOT as ARCHIVE
from switch_collect import SOURCE, TRAIN, audit_prefix, files
from switch_expand import schedule
from tempo_reward import Tempo
from tempo_trial import NATURAL, ROOT, actors, validate_split
from v9_collect import ACTOR, ROLES, digest, read
from v9_data import load_parent

SEED = 96853
SAMPLES = 384
STRATA = ("repeat", "extra", "new", "natural")


def paths():
    """Validate every intervention schedule before decoding any rewards."""
    validate_split()
    audit_prefix("train")
    for s in TRAIN:
        for role in ROLES:
            yield "repeat", role, s, ARCHIVE / "train" / f"{role}-{s}.gz"
    plan, _ = schedule()
    spec = ["sweep", digest(ACTOR), *map(digest, files()), list(TRAIN)]
    for j, roots in enumerate(plan):
        src = ARCHIVE / "extra" / str(j)
        if (
            json.loads((src / "config.json").read_text()) != spec
            or json.loads((src / "roots.json").read_text()) != roots
            or {f.stem for f in src.glob("*.gz")} != set(roots)
        ):
            raise ValueError("stale supplementary rollouts")
        for key, i in roots.items():
            g, *forks = read(src / f"{key}.gz")
            if (
                g != read(SOURCE / f"{key}.gz")[0]
                or not forks
                or any(r["fork"][0] != i for r in forks)
            ):
                raise ValueError("wrong supplementary menu")
            role, s = key.split("-")
            yield "extra", role, int(s), src / f"{key}.gz"
    check(ROOT / "new", actors("collect"), NATURAL, "sweep")
    for s in NATURAL:
        for role in ROLES:
            yield "new", role, s, ROOT / "new" / f"{role}-{s}.gz"


def choose(groups, n, rng):
    """Equal mass per non-empty act, then menu, then continuation and decision."""
    acts = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for act, root, seq, row in groups:
        acts[act][root][seq].append(row)
    if not acts:
        raise ValueError("empty decision pool")
    rows = []
    prob = []
    for screens in acts.values():
        for branches in screens.values():
            for xs in branches.values():
                rows.extend(xs)
                prob.extend(
                    [1 / (len(acts) * len(screens) * len(branches) * len(xs))] * len(xs)
                )
    c = np.cumsum(prob)
    c[-1] = 1.0
    sel = np.searchsorted(c, (np.arange(n) + rng.random()) / n)
    return [rows[i] for i in sel]


def collect_sample(
    *, additional=(), exclude=frozenset(), scorer=Tempo, observe_menu=None
):
    rng = np.random.default_rng(SEED)
    bins = defaultdict(list)
    menus = []
    guards = []
    seen = set()
    counts = defaultdict(Counter)
    file_digest = sha256()
    rules = {k: scorer(k) for k in ROLES}
    strata = STRATA + (("extension",) if additional else ())
    for group, role, seed, path in (*paths(), *additional):
        # Always score all three columns before the choice of training arm.
        for ext in (".gz", ".bin", ".bin.h"):
            file_digest.update(bytes.fromhex(digest(path.with_suffix(ext))))
        games = read(path)
        states, rows, eps, grids = load_parent(
            (role, seed, path), None, taste=rules[role].base, sweep=group != "repeat"
        )
        parents = {(i): (act, opts) for act, _, opts, _, i in games[0]["picks"]}
        slots = {i: np.full((*g.shape[:2], 3), np.nan) for i, g in grids.items()}
        ends = np.array([e[1] for e in eps])
        outcome = {}
        for seq, g in enumerate(games):
            if seq == 0 and group != "new":
                continue
            w, s = eps[seq][2:4]
            # Column zero is also the value target for the win critic.
            value = np.array([w, s, rules[role].target(g)])
            if not (0 <= value[1] <= w and 0 <= value[2] <= w):
                raise ValueError("bad payoff")
            outcome[seq] = value
            if seq:
                i, _, rep, a, _ = g["fork"]
                slots[i][rep, a] = value
                counts[group]["continuations"] += 1
            else:
                counts["natural"]["games"] += 1
            counts[group if seq else "natural"]["decisions"] += g["end"] - g["start"]
        for i, y in slots.items():
            if (role, seed, i) in seen or not np.array_equal(y[:, :, :2], grids[i]):
                raise ValueError("duplicate root or changed rewards")
            seen.add((role, seed, i))
            act, opts = parents[i]
            if observe_menu is not None:
                observe_menu(path, i)
            menus.append((role, act, group, rows[i], y, opts))
            counts[group]["act_" + str(act)] += 1
            counts[group]["menus"] += 1
            counts[group]["options"] += len(opts)
        if group == "new":
            eligible = [
                i
                for i in parents
                if i not in slots
                and rows[i]["n_classes"] > 1
                and (role, seed, i) not in exclude
            ]
            if eligible:
                guards.extend(
                    rows[eligible[j]]
                    for j in np.linspace(
                        0, len(eligible) - 1, min(8, len(eligible)), dtype=int
                    )
                )
        for i, r in rows.items():
            if not r["sample"]:
                continue
            seq = int(np.searchsorted(ends, i, side="right"))
            if seq not in outcome:
                continue
            if seq:
                idx, act, _, _, _ = games[seq]["fork"]
                if i < games[0]["end"] or i == idx:
                    raise ValueError("intervention leaked into PPO")
                root = (seed, idx)
            else:
                act, root = 0, seed
            row = dict(
                r,
                h=states["h"][i].copy(),
                outcome=outcome[seq],
                key=(group, role, seed, idx if seq else None, i),
            )
            bins[role, r["is_combat"], group if seq else "natural"].append(
                (act, root, seq, row)
            )
    sample = defaultdict(list)
    trace = sha256()
    unique = set()
    for role in ROLES:
        for t in (False, True):
            for name in strata:
                selected = choose(bins[role, t, name], SAMPLES, rng)
                for row in selected:
                    unique.add(row["key"])
                    trace.update(json.dumps(row["key"]).encode())
                    trace.update(row["logits"].tobytes())
                    trace.update(row["h"].tobytes())
                    trace.update(bytes([row["a"]]))
                sample[role, t, name != "natural"].extend(selected)
    info = {
        "sources": dict(counts),
        "draws": sum(map(len, sample.values())),
        "unique": len(unique),
        "menus": len(menus),
        "options": sum(len(opts) for *_, opts in menus),
        "guards": len(guards),
        "files_sha256": file_digest.hexdigest(),
        "sample_sha256": trace.hexdigest(),
    }
    return sample, menus, guards, info


def ppo_targets(model, sample, label):
    import torch

    result = defaultdict(list)
    for (role, t, branch), xs in sample.items():
        with torch.no_grad():
            h = torch.from_numpy(np.stack([r["h"] for r in xs]))
            values = np.column_stack(
                [
                    head[int(t)](h).flatten().numpy()
                    for head in (model.values, model.joy)
                ]
            )
        for r, v in zip(xs, values, strict=True):
            y = r["outcome"][
                [0, 2 if label in ("tempo", "cascade", "reprise", "duet") else 1]
            ]
            if label == "win":
                # Even the zero-weight logging channel sees no play-style label.
                y[1] = 0
            result[role, t, branch].append(dict(r, target=y, adv=y - v))
    return result
