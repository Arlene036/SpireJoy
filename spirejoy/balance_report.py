"""Read-only, paired audit on a development panel. Training never imports this."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from balance_fit import FILL, ROOT, SELECTED, STARTS, plan, validate
from balance_probe import ACTORS
from balance_tempo import tally
from cover_trial import evaluator
from curve_fresh import FRESH, actors, folder
from effect_rules import load_vocab
from match_report import cluster, high_turnover
from pulse_report import assess
from pulse_reward import REFERENCE, Pulse
from v5_report import CARDS
from v9_collect import ROLES, digest, read
from vector_pilot import inputs
from video_rules_audit import check_manifest


def training_audit():
    """Card-level readout on completed interventions, never a sampling list."""
    files = [f for _, _, f in inputs()]
    files.extend(SELECTED / f"{k}-{s}.gz" for k in ROLES for s in STARTS)
    initial = len(files)
    for i, part in enumerate(plan()[0]):
        files.extend(FILL / str(i) / (key + ".gz") for key in part)
    rules = {k: Pulse(k) for k in ROLES}
    by_role = {k: {n: Counter() for n in CARDS[k]} for k in ROLES}
    vocab = load_vocab()
    num = 0
    for index, file in enumerate(files):
        role = file.stem.split("-")[0]
        g, *forks = read(file)
        menus = {j: opts for _, _, opts, _, j in g["picks"]}
        groups = defaultdict(dict)
        for child in forks:
            uid, _, rep, a, n = child["fork"]
            if a in groups[uid, rep] or n != len(menus[uid]):
                raise ValueError("duplicate or mismatched intervention")
            groups[uid, rep][a] = child
        for (root, rep), runs in groups.items():
            opts = menus[root]
            if set(runs) != set(range(len(opts))):
                raise ValueError("missing option")
            num += len(runs)
            labels = [
                vocab[v][1].removesuffix("_CARD") if k == 17 else None for k, v in opts
            ]
            if set(labels).isdisjoint(CARDS[role]):
                continue
            u = np.array(
                [
                    0.2 * int(runs[i]["won"]) + 0.8 * rules[role].target(runs[i])
                    for i in range(len(opts))
                ]
            )
            for i, name in enumerate(labels):
                if name not in by_role[role]:
                    continue
                c = by_role[role][name]
                c["menus"] += int(rep == 0)
                c["fill_menus"] += int(rep == 0 and index >= initial)
                c["forced"] += 1
                c["wins"] += int(runs[i]["won"])
                if len(opts) > 1:
                    c["comparisons"] += 1
                    c["gain_sum"] += float(u[i] - np.delete(u, i).mean())
    if num != 1244:
        raise ValueError("wrong intervention count")
    return by_role


def diagnostics():
    d = json.loads((ROOT / "probe.json").read_text())
    if d["actors"] != {k: digest(p) for k, p in ACTORS.items()} or d["inputs"] != [
        digest(ROOT / f"answers{i}.json") for i in range(2)
    ]:
        raise ValueError("outdated probe")
    return d


def report():
    training = {k: validate(k) for k in ("win", "pulse")}
    if training["win"]["training"] != training["pulse"]["training"]:
        raise ValueError("unpaired training")
    for d in training.values():
        d.pop("seed")
        d.pop("seconds")
    paths = {
        "instinct": folder("cover", "instinct"),
        "cover_win": folder("cover", "win"),
        "cover": folder("cover", "pulse"),
        "win": ROOT / "eval-win",
        "pulse": ROOT / "eval-pulse",
    }
    controls = {"instinct": "instinct", "cover_win": "win", "cover": "pulse"}
    weights = actors("cover")
    old = json.loads(Path("results/curve_fresh.json").read_text())
    comm = json.loads(Path("results/cover.json").read_text())
    out = {
        "training": training,
        "actors": {},
        "binary": digest(evaluator()),
        "calibration": digest(REFERENCE),
        "starts_per_role": len(FRESH),
        "roles": {},
        "probe": diagnostics(),
    }
    for arm, path in paths.items():
        expected = (
            training[arm]["actors"]
            if arm in training
            else [digest(f) for f in weights[controls[arm]]]
        )
        if check_manifest(path, "eval", FRESH) != [out["binary"], *expected] or len(
            list(path.glob("*.gz"))
        ) != len(FRESH) * len(ROLES):
            raise ValueError("panel missing or changed")
        out["actors"][arm] = expected
    rows = {k: {} for k in paths}
    for role in ROLES:
        info = out["roles"][role] = {
            "community": comm["roles"][role]["community"],
            "policies": {},
        }
        for arm, path in paths.items():
            data, meta = assess(role, path, FRESH)
            rows[arm][role] = data
            meta.pop("old_score")
            meta.pop("mean_reward")
            if arm in controls:
                ref = old["roles"][role][controls[arm]]
                if any(
                    meta[k] != ref[k]
                    for k in (
                        "wins",
                        "proxy_high",
                        "observed_only",
                        "skips",
                        "menus",
                        "win_checks",
                    )
                ):
                    raise ValueError("changed control")
            meta["tempo"] = tally(path, role, FRESH, data)
            info["policies"][arm] = meta
    out["vs"] = {
        k: {
            "pooled": cluster(rows[k], rows["pulse"]),
            **{r: high_turnover(rows[k][r], rows["pulse"][r]) for r in ROLES},
        }
        for k in paths
        if k != "pulse"
    }
    out["interventions"] = training_audit()
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
