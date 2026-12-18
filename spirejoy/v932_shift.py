"""Compare changes on paired simulation targets, including both action directions."""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v9_collect import ROLES, digest, weights
from v9_data import decode
from v918_collect import ROLLS, spec
from v928_eight import prepare_eight
from v929_weight import weighted_pairs
from v932_focus import leaders, save_once


def observe(stats, kinds, logits, reference, pairs):
    """Directions come only from the simulator. Action IDs are diagnostic here."""
    z = np.asarray(logits, dtype=np.float64)
    if (
        z.shape != (2, len(kinds))
        or not np.isfinite(z).all()
        or len(reference) != len(kinds)
    ):
        raise ValueError("misaligned legal actions")
    top = leaders(reference)
    for i, j in pairs:
        left, right = int(kinds[i]), int(kinds[j])
        old, new = z[:, i] - z[:, j]
        for key in (
            "all",
            f"{left}_over_{right}",
            "challenge" if j in top and i not in top else "other",
        ):
            stats[key].update(
                pairs=1,
                correct_before=int(old > 0),
                correct_after=int(new > 0),
                improved=int(new > old),
                worsened=int(new < old),
                delta_sum=float(new - old),
                to_correct=int(old <= 0 < new),
                to_incorrect=int(new <= 0 < old),
            )


def run(version):
    import torch

    from v8_model import pack, read_policy

    torch.set_num_threads(1)
    control, trial = [
        Path("runs/v9" + str(v)) for v in (int(version) - 1, int(version))
    ]
    reuse = int(version) >= 34
    panel, signature = prepare_eight(
        output=trial, boss_pool="mean_reuse" if reuse else "mean_chain"
    )
    previous = (
        json.loads((trial / "weights.json").read_text())["control_sha256"]
        if int(version) == 34
        else signature
    )
    checks = json.loads((trial / "rank-audit.json").read_text())
    policies = []
    for folder in (control, trial):
        files = weights(folder / "V9")
        meta = json.loads((folder / "V9/summary.json").read_text())
        if (
            meta["rank_grid_sha256"] != (previous if folder == control else signature)
            or meta["actors"] != list(map(digest, files))
            or not (folder / "blend.complete").is_file()
        ):
            raise ValueError("unmatched comparisons")
        policies.append(read_policy(files[0])[0].eval())
    output = {}
    with torch.no_grad():
        for key in ("A", "B"):
            stats = output[key] = {r: defaultdict(Counter) for r in ROLES}
            remaining = iter(panel[key])
            _, schedule = spec(key)
            for (role, seed), indices in schedule.items():
                rows = {
                    r["index"]: r
                    for r in decode(ROLLS / key / "train" / f"{role}-{seed}.bin")
                    if r["index"] in indices
                }
                for ix in indices:
                    who, _, grid = next(remaining)
                    r = rows[ix]
                    if (
                        who != role
                        or r["dtype"] != 10
                        or grid.shape[1] != r["n_classes"]
                    ):
                        raise ValueError("wrong menu")
                    batch = pack([r])
                    z = np.stack(
                        [m.policy(batch)[0].double().numpy() for m in policies]
                    )
                    observe(
                        stats[role],
                        r["cls_kind"],
                        z,
                        r["logits"],
                        weighted_pairs(grid, 0.8),
                    )
            if next(remaining, None) is not None:
                raise ValueError("surplus rows")
            for role in ROLES:
                ref = checks[key][role]["actual"]["overall"]
                for k in (
                    "pairs",
                    "correct_before",
                    "correct_after",
                    "to_correct",
                    "to_incorrect",
                ):
                    if ref.get(k, 0) != stats[role]["all"][k]:
                        raise ValueError("different evaluation actors or targets")
                if stats[role]["all"]["improved"] != ref.get("margin_improved", 0):
                    raise ValueError("changed pair direction")
    save_once(trial / "shift.json", output)


def paired_auto(control, trial):
    """Decompose discard-trigger counts by matched wins and changed survival."""
    from v9_collect import ACTOR, PANEL, read
    from v9_score import fights
    from v95_repeat import NEW
    from v926_pairs import build_record

    def bosses(game):
        return {k: v["boss"] for k, v in game["bosses"].items()}

    if len(set(NEW) | set(PANEL)) != 96 or not (trial / "blend.complete").is_file():
        raise ValueError("incomplete or overlapping evaluation")
    ref = json.loads((trial / "pooled.json").read_text())
    report = {role: defaultdict(Counter) for role in ROLES}
    versions = ["V9." + p.name[2:] for p in (control, trial)]
    for sub, ids in (("eval", PANEL), ("repeat", NEW)):
        folders = []
        for root, label in zip((control, trial), versions, strict=True):
            folder = root / sub if sub == "eval" else root / sub / label
            if json.loads((folder / "config.json").read_text()) != [
                "eval",
                digest(ACTOR),
                *map(digest, weights(root / "V9")),
                list(ids),
            ]:
                raise ValueError("changed panel or actor")
            folders.append(folder)
        for role, rows in report.items():
            for seed in ids:
                games = []
                for folder in folders:
                    (game,) = read(folder / f"{role}-{seed}.gz")
                    if game["start"] or {"fork", "explore", "suffix_law"}.intersection(
                        game
                    ):
                        raise ValueError("expected a natural evaluation")
                    games.append(game)
                a, b = games
                x, y = [
                    sum(z["stats"].get("discard_auto", 0) for z in fights(g, k=None))
                    if g["won"]
                    else 0
                    for g in games
                ]
                groups = ["all"]
                if a["won"] and b["won"]:
                    same = (
                        sorted(a["deck"]) == sorted(b["deck"])
                        and bosses(a) == bosses(b)
                        and build_record(a) == build_record(b)
                    )
                    groups.extend(["both", "matched" if same else "changed"])
                else:
                    groups.append(
                        "only_trial"
                        if b["won"]
                        else "only_control"
                        if a["won"]
                        else "neither"
                    )
                for group in groups:
                    rows[group].update(
                        starts=1,
                        before=x,
                        after=y,
                        before_positive=int(x > 0),
                        after_positive=int(y > 0),
                        up=int(y > x),
                        down=int(x > y),
                    )
    for role, rows in report.items():
        for label, key in zip(versions, ("before", "after"), strict=True):
            r = ref[role]["policies"][label]
            if (
                rows["all"][key] != r["discard_auto_full"]
                or rows["all"][key + "_positive"] != r["discard_auto_wins"]
            ):
                raise ValueError("changed discard trigger counts")
    save_once(trial / "paired-auto.json", report)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--trial", choices=("32", "33", "34", "35"), required=True)
    version = parser.parse_args().trial
    run(version)
    root = Path("runs/v9" + version)
    paired_auto(Path("runs/v9" + str(int(version) - 1)), root)
    if int(version) >= 34:
        from v934_audit import run as redraw_audit

        redraw_audit(int(version))
    if all(
        (root / f).is_file()
        for f in (
            "margins.json",
            "panels.json",
            "after.csv",
            "duration.json",
            "participation.csv",
        )
    ):
        (root / "diagnostics.complete").touch(exist_ok=True)
