"""Off-policy diagnostics. Never import these probes into the training run."""

import argparse
from collections import Counter, defaultdict

import numpy as np

import braid_fit
import braid_rewards
import horizon_choices
import tandem_alignment
import tandem_hold
import tandem_probe
import wake_checks
import wake_rewards
from braid_forks import ROOT
from joyrm.braid import BraidRewardModel
from joyrm.wake import thin
from junction_data import write
from pulse_reward import Pulse
from rise_signal import contrast
from soft_fit import actor_files
from v9_collect import ROLES
from weave_checks import context

VARIANTS = ("binary", "wake", "braid", "no_growth", "no_gap", "no_weak")


def variants(r):
    if not r["reward"]:
        return dict.fromkeys(VARIANTS, 0.0)
    j = r["joy"]
    cost = r["gap_cost"]
    return {
        "binary": 1.0,
        "wake": r["wake_reward"],
        "braid": r["reward"],
        "no_growth": 0.1 + 0.9 * (j - r["growth_bonus"]) ** 2,
        "no_gap": 0.1 + 0.9 * (j + cost) ** 2,
        "no_weak": 0.1 + 0.9 * (j + (cost if r["off_axis"] < 1 else 0.0)) ** 2,
    }


def diagnostics():
    judge = BraidRewardModel()
    y = braid_rewards.load()
    groups = defaultdict(list)
    stats = defaultdict(Counter)
    for split, key, i, _, g in wake_rewards.inputs():
        r = judge.evaluate(g)
        if r["reward"] != y[split][key][i]:
            raise ValueError("standalone score drift")
        hero = key.split("-")[0]
        if split != "natural":
            v = variants(r)
            groups[hero, split, key].append([v[t] for t in VARIANTS])
        if g["won"]:
            c = stats[hero]
            c.update(wins=1, score_diff=int(abs(r["reward"] - r["wake_reward"]) > 1e-9))
            if r["gap_cost"] > 0:
                c[str(r["off_axis"])] += 1
            for f in r["growth_flow"]:
                c["battles"] += 1
                c["grants"] += len(f["grants"])
                c["links"] += len(f["hits"])
                c["triggers"] += sum(g["mode"] == "trigger" for g in f["grants"])
                c["removed"] += sum(g["gain"] - g["kept"] for g in f["grants"])
                c["links_fights"] += int(bool(f["hits"]))
    terms = {}
    for h in ROLES:
        metrics = defaultdict(Counter)
        for (hero, _, _), rows in groups.items():
            if h != hero:
                continue
            values = np.asarray(rows).reshape(-1, 4, len(VARIANTS))
            for i, k in enumerate(VARIANTS):
                if k != "braid":
                    metrics[k].update(contrast(values[:, :, i], values[:, :, 2]))
        if metrics["binary"]["menus"] != 80:
            raise ValueError("incomplete comparisons")
        terms[h] = metrics
    write(ROOT / "signals.json", {"terms": terms, "evidence": stats})
    print(stats, flush=True)


def weights(key):
    if key == "rules":
        braid_fit.validate()
        return actor_files(braid_fit.FOLDER)
    return wake_checks.weights("rules" if key == "wake" else key)


def menus():
    labels = {
        "rules": "Braid",
        "binary": "纯胜负",
        "wake": "Wake",
        "instinct": "原版 Instinct",
        "parent": "训练起点",
    }
    horizon_choices.generate(
        root=ROOT, policies=lambda: {k: weights(k)[-1] for k in labels}, labels=labels
    )
    write(
        ROOT / "context.json",
        {k: context(k, get_weights=weights) for k in ("rules", "binary", "wake")},
    )
    tandem_probe.main(ROOT, weights)


def reserve():
    judge = BraidRewardModel()
    pulse = {h: Pulse(h) for h in ROLES}
    rows = defaultdict(list)
    panel = defaultdict(list)
    for k, g in wake_rewards.held():
        r = judge.evaluate(g)
        p = pulse[k[0].split("-")[0]]
        rows[k].append(
            dict(
                win=g["won"],
                high=g["won"] and p.target(thin(g)) >= p.reference["cut"],
                **variants(r),
            )
        )
        panel[k].append([int(g["won"]), r["reward"], r.get("wake_reward", 0)])
    if (
        len(rows) != 160
        or sum(map(len, rows.values())) != 784
        or any(len(v) not in (4, 12) for v in rows.values())
    ):
        raise ValueError("incomplete reserved suffixes")
    report = {
        h: tandem_alignment.describe(
            {
                k: v
                for k, v in rows.items()
                if h == "overall" or k[0].startswith(h + "-")
            },
            VARIANTS,
            "braid",
        )
        for h in (*ROLES, "overall")
    }
    write(ROOT / "alignment.json", report)
    print(report["overall"], flush=True)


def transfer():
    """Measure the PPO and projection separately under the same held suffixes."""
    import torch

    import canopy_fit
    import tandem_data
    from chord_loss import preferences
    from relay_cache import paths
    from replica_probe import scores
    from v8_model import read_policy
    from v9_data import decode
    from wake_transfer import compare

    torch.set_num_threads(1)
    y = braid_rewards.load()
    orders = []
    for m, _ in canopy_fit.groups(canopy_fit.data.load()):
        orders.append((m, "expanded" if m["key"] in y["expanded"] else "original"))
    orders.extend((m, "density") for m in tandem_data.load())
    trial = braid_fit.validate()
    checkpoint = torch.load(
        braid_fit.FOLDER / "joint.pt", weights_only=True, map_location="cpu"
    )
    stages = np.array(checkpoint["menu_logits"])
    if stages.shape != (5, 160, 4):
        raise ValueError("nonstandard comparison")
    data = []
    keys = []
    train = []
    for m, split in orders:
        key = m["key"]
        h, s = key.split("-")
        files, _ = paths("binary", h, int(s))
        row = next(r for r in decode(files[1]) if r["index"] == m["idx"])
        data.append(
            {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in row.items()}
        )
        keys.append((key, m["idx"]))
        train.append(np.array(y[split][key]).reshape(-1, 4))
    nets = {
        k: np.array(scores(read_policy(weights(k)[-1])[0].eval(), data))
        for k in ("binary", "wake", "rules")
    }
    if not np.array_equal(stages[-1].argmax(1), nets["rules"].argmax(1)):
        raise ValueError("draft export drift")
    panel = defaultdict(list)
    judge = BraidRewardModel()
    proxy = {h: Pulse(h) for h in ROLES}
    for k, g in wake_rewards.held():
        p = proxy[k[0].split("-")[0]]
        r = judge.evaluate(g)
        panel[k].append(
            [
                int(g["won"]),
                r["reward"],
                r.get("wake_reward", 0),
                int(g["won"] and p.target(thin(g)) >= p.reference["cut"]),
            ]
        )
    if set(keys) != set(panel) or len(panel) != 160:
        raise ValueError("missing menus")
    tandem_hold.evaluate(
        {k: [x[:3] for x in v] for k, v in panel.items()},
        {
            k: weights("rules" if k == "braid" else k)[-1]
            for k in ("binary", "wake", "braid")
        },
        ROOT,
        "braid",
        "wake",
    )
    held = np.stack([np.array(panel[k]).reshape(-1, 4, 4).mean(0) for k in keys])
    out = {}
    for label, z in {
        "initial": stages[0],
        "ppo": stages[-2],
        "adjusted": stages[-1],
        "control": nets["binary"],
    }.items():
        j = z.argmax(1)
        p = np.array([preferences(y)[a].mean() for y, a in zip(train, j, strict=True)])
        v = held[np.arange(len(j)), j].mean(0)
        c = Counter()
        for a, t, b in zip(nets["binary"], train, z, strict=True):
            c.update(compare((t > 0).astype(float), t, a, b))
        out[label] = {
            "switches": int((j != stages[0].argmax(1)).sum()),
            "preference": float(p.mean()),
            "win": v[0],
            "reward": v[1],
            "high": v[3],
            "against_binary": c,
        }
    write(ROOT / "projection.json", {"metrics": out, "actors": trial["actors"]})
    print(out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("score", "policy"))
    if cli.parse_args().mode == "score":
        diagnostics()
        reserve()
    else:
        transfer()
        menus()
