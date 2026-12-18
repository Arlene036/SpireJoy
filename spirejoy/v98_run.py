"""Four joint PPO passes over verified, immutable source batches."""

import fcntl
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import torch

from v8_train import chunks
from v9_collect import PANEL, PARENT, ROLES, ROOT, collect, digest, weights
from v9_data import FULL_POOLS
from v9_run import done
from v9_train import checked_forward, merge, post_menu, ppo, prepare, ranking, restore
from v91_run import local_panel
from v92_rank import stable_pairs
from v97_run import BLOCK, REFERENCE, SCALE, SOURCE
from v97_run import MODEL as CONTROL
from v97_run import OUT as PREV
from v97_sampling import expand

OUT = Path("runs/v98")
MODEL = OUT / "V9"
EPOCHS = 4


@torch.no_grad()
def sample(
    control, *, folder=PREV, block=BLOCK, boss_pool="peak", tail=False, combat_lam=0.95
):
    """Always use rollout-time hidden states, critics and action distributions."""
    initial, _ = restore(SOURCE)
    dense = defaultdict(list)
    tasks = [(r, s, folder / "train" / f"{r}-{s}.gz") for s in block for r in ROLES]
    cfg = json.loads((folder / "train/config.json").read_text())
    if (
        cfg[0] != ("tail4_all" if tail else "explore4_all")
        or cfg[2:5] != [*control["source"], list(block)]
        or control["source"] != list(map(digest, weights(SOURCE)))
    ):
        raise ValueError("wrong PPO source")
    groups, menus, totals = prepare(
        tasks,
        initial,
        json.loads((ROOT / "calibration.json").read_text()),
        block.start,
        build_lam=1.0,
        combat_lam=combat_lam,
        all_rewards=dense,
        boss_pool=boss_pool,
    )
    if (
        (
            folder == PREV
            and any(
                totals[k] != v
                for k, v in control["training"].items()
                if boss_pool == "peak" or not k.endswith("_J")
            )
        )
        or control["alpha"] != 0.8
        or control["build_lam"] != 1
        or control["suffix_temperature"] != 4
        or not control["all_suffix_rewards"]
        or control["build_head_lr_multiplier"] != SCALE
        or control["rank_alpha"] != 0.8
    ):
        raise ValueError("treatment mismatch")
    # Recheck parity only with the frozen source. Later models must be free to move.
    summary = Counter()
    for r in ROLES:
        for t in [False, True]:
            rows = groups[r, t, False] + groups[r, t, True]
            if not t:
                rows = expand(rows, dense[r])
            for batch in chunks(rows):
                checked_forward(initial, batch, t, summary)
    for batch in chunks([row for _, row, _ in menus]):
        checked_forward(initial, batch, False, summary)
    print("verified source", summary, flush=True)
    return groups, menus, dense, totals


def batch_for_epoch(epoch, alternate, *, fresh=False):
    if not 1 <= epoch <= EPOCHS:
        raise ValueError("invalid epoch")
    if fresh:
        if not alternate:
            raise ValueError("fresh batches require two initial blocks")
        return "ABCD"[epoch - 1]
    return "B" if alternate and epoch % 2 == 0 else "A"


def train(
    *,
    out=OUT,
    fix_spread=False,
    alternate=None,
    second_folder=None,
    boss_pool="peak",
    reset_build_momentum=False,
    tail=False,
    fixed_bias=False,
    reward_spread=False,
    build_block_scale=1.0,
    relative_rank=False,
    confirmed_only=False,
    diagnostic_rank=False,
    private_rank=False,
    rollout_folder=None,
    fresh_batches=None,
    combat_lam=0.95,
    eight_repeats=False,
    weighted_rank=False,
    joint_win_rank=False,
    focus_top=False,
    center_kinds=False,
    detach_spread=False,
):
    if detach_spread != (out == Path("runs/v935")):
        raise ValueError("unexpected ranking scale gradient")
    reuse = out in (Path("runs/v934"), Path("runs/v935"))
    if reuse != (boss_pool == "mean_reuse"):
        raise ValueError("wrong archive for repeat use")
    if center_kinds != (out == Path("runs/v933") or reuse):
        raise ValueError("wrong archive for conditional comparisons")
    if focus_top != (out in (Path("runs/v932"), Path("runs/v933")) or reuse):
        raise ValueError("wrong archive for leader comparisons")
    if joint_win_rank and not weighted_rank:
        raise ValueError("joint-win ranking requires weighted pairs")
    if weighted_rank and not eight_repeats:
        raise ValueError("weighted rank requires the eight-draw control")
    chain = out == Path("runs/v931") or focus_top
    if boss_pool in ("mean_chain", "mean_reuse") and (
        not chain or not weighted_rank or joint_win_rank
    ):
        raise ValueError("connected reward needs the weighted all-outcome control")
    if chain and boss_pool not in ("mean_chain", "mean_reuse"):
        raise ValueError("expected connected reward")
    if eight_repeats and (
        boss_pool not in ("mean_blend", "mean_chain", "mean_reuse")
        or alternate is None
        or alternate[1] is not None
    ):
        raise ValueError("eight repeats require the matched blend control")
    if combat_lam != 0.95 and (combat_lam != 1.0 or boss_pool != "mean_curve"):
        raise ValueError("Combat GAE ablation requires the curve control")
    if boss_pool in FULL_POOLS and (
        not (tail and fixed_bias and fix_spread)
        or fresh_batches is not None
        or any(
            (
                reward_spread,
                reset_build_momentum,
                private_rank,
                diagnostic_rank,
                relative_rank,
                confirmed_only,
                build_block_scale != 1,
            )
        )
    ):
        raise ValueError("full window requires the fixed-bias ABAB control")
    if fresh_batches is not None and (
        set(fresh_batches) != {"C", "D"}
        or alternate is None
        or alternate[1] is not None
        or not (fixed_bias and fix_spread and tail)
        or any(
            (
                reward_spread,
                reset_build_momentum,
                private_rank,
                diagnostic_rank,
                relative_rank,
                confirmed_only,
                build_block_scale != 1,
            )
        )
    ):
        raise ValueError("fresh batches require the full fixed-bias control")
    if sum((diagnostic_rank, confirmed_only, private_rank)) > 1:
        raise ValueError("cannot combine ranking ablations")
    if (confirmed_only or diagnostic_rank or private_rank) and (
        relative_rank
        or not fixed_bias
        or not fix_spread
        or reward_spread
        or build_block_scale != 1
        or alternate is None
        or alternate[1] is not None
    ):
        raise ValueError("rank ablation requires the unchanged fixed-bias control")
    if relative_rank and (
        not fixed_bias
        or not fix_spread
        or reward_spread
        or build_block_scale != 1
        or alternate is None
        or alternate[1] is not None
    ):
        raise ValueError("relative rank requires the unchanged fixed-bias control")
    if not math.isfinite(build_block_scale) or build_block_scale <= 0:
        raise ValueError("invalid Build block learning rate")
    if build_block_scale != 1 and (
        not fixed_bias
        or reward_spread
        or not fix_spread
        or alternate is None
        or alternate[1] is not None
    ):
        raise ValueError(
            "Build block trial requires the unchanged fixed-bias comparator"
        )
    if reward_spread and not fixed_bias:
        raise ValueError("reward spread requires fixed exploration bias")
    rollouts = rollout_folder or out
    if (fixed_bias or rollout_folder is not None) and not tail:
        raise ValueError("expected tail rollouts")
    model_dir = out / "V9"
    if (out == OUT) == fix_spread:
        raise ValueError("refusing to mix ranking treatments")
    if not done(CONTROL) or not (PREV / "repeat/evaluated").exists():
        raise ValueError("missing control")
    control = json.loads((CONTROL / "summary.json").read_text())
    if boss_pool != "peak" and (
        boss_pool not in ("mean", *FULL_POOLS)
        or alternate is None
        or alternate[1] is not None
        or second_folder is None
    ):
        raise ValueError(
            "mean training needs the unchanged rollout source and both frozen batches"
        )
    if reset_build_momentum and boss_pool != "mean":
        raise ValueError("requires the mean-score experiment from the rollout source")
    if tail and (
        reset_build_momentum
        or boss_pool not in ("mean", *FULL_POOLS)
        or second_folder != rollouts / "B"
    ):
        raise ValueError("tail behavior requires matching data and inherited momentum")
    batches = {
        "A": sample(
            control,
            folder=rollouts / "A" if tail else PREV,
            combat_lam=combat_lam,
            boss_pool=boss_pool,
            tail=tail,
        )
    }
    parent = SOURCE if fix_spread else CONTROL
    start_epoch = 1 if fix_spread else 2
    if alternate is not None:
        block, shared_parent = alternate
        if not fix_spread or set(BLOCK).intersection(block):
            raise ValueError("invalid alternation control")
        if shared_parent is not None:
            if not done(shared_parent):
                raise ValueError("missing shared epoch")
            shared = json.loads((shared_parent / "summary.json").read_text())
            if (
                shared["epoch"] != 1
                or not shared["fix_spread"]
                or shared["parent"] != control["source"]
                or shared["training"] != control["training"]
                or shared.get("boss_pool", "peak") != boss_pool
            ):
                raise ValueError("epoch one does not match")
            parent = shared_parent
            start_epoch = 2
        batches["B"] = sample(
            control,
            folder=second_folder or out,
            combat_lam=combat_lam,
            block=block,
            boss_pool=boss_pool,
            tail=tail,
        )
    selector = stable_pairs
    rank_hash = None
    if eight_repeats:
        from v928_eight import prepare_eight, stable_eight

        pooled_menus, rank_hash = prepare_eight(
            batches, out, rollouts, boss_pool=boss_pool
        )
        selector = stable_eight
        if joint_win_rank:
            from v930_joint import joint_win_pairs, preflight

            preflight(pooled_menus, rank_hash)
            selector = joint_win_pairs
        elif weighted_rank:
            from v929_weight import weighted_pairs

            if detach_spread:
                from v935_probe import preflight
            elif reuse:
                from v934_profile import preflight
            elif focus_top:
                from v932_focus import preflight
            elif boss_pool == "mean_chain":
                from v931_profile import preflight
            else:
                from v929_weight import preflight

            if focus_top:
                preflight(pooled_menus, rank_hash, output=out)
            else:
                preflight(pooled_menus, rank_hash)
            selector = weighted_pairs

    def comparison_count(rows):
        return sum(len(selector(grid, 0.8)) for _, _, grid in rows)

    counts = {
        k: comparison_count(pooled_menus[k] if eight_repeats else data[1])
        for k, data in batches.items()
    }
    masks, confirmation = {}, None
    if confirmed_only:
        from v918_confirm import prepare_confirmation

        masks, confirmation = prepare_confirmation(batches, out, rollouts)
    totals_by_block = {key: data[3] for key, data in batches.items()}
    fresh = fresh_batches is not None
    for epoch in range(start_epoch, EPOCHS + 1):
        batch = batch_for_epoch(epoch, alternate is not None, fresh=fresh)
        if fresh and epoch > 2:
            # Keep one new panel in memory. Targets always come from the frozen
            # rollout policy, even though the learner advances through A-D.
            batches.clear()
            folder, block = fresh_batches[batch]
            batches[batch] = sample(
                control, folder=folder, block=block, boss_pool=boss_pool, tail=tail
            )
            totals_by_block[batch] = batches[batch][3]
        groups, menus, dense, totals = batches[batch]
        active_menus = pooled_menus[batch] if eight_repeats else menus
        dest = model_dir if epoch == EPOCHS else out / f"epoch{epoch}"
        prev = list(map(digest, weights(parent)))
        if done(dest):
            info = json.loads((dest / "summary.json").read_text())
            if (
                info["epoch"] != epoch
                or info.get("combat_lam", 0.95) != combat_lam
                or info.get("batch", "A") != batch
                or info.get("boss_pool", "peak") != boss_pool
                or info.get("reset_build_momentum", False) != reset_build_momentum
                or info.get("tail", False) != tail
                or info.get("fixed_bias", False) != fixed_bias
                or info.get("reward_spread", False) != reward_spread
                or info.get("relative_rank", False) != relative_rank
                or info.get("diagnostic_rank", False) != diagnostic_rank
                or info.get("private_rank", False) != private_rank
                or info.get("confirmation_sha256") != confirmation
                or info.get("rank_grid_sha256") != rank_hash
                or info.get("ranking_repeats", 4) != (8 if eight_repeats else 4)
                or info.get("weighted_rank", False) != weighted_rank
                or info.get("joint_win_rank", False) != joint_win_rank
                or info.get("focus_top", False) != focus_top
                or info.get("center_kinds", False) != center_kinds
                or info.get("detach_spread", False) != detach_spread
                or (eight_repeats and info.get("pair_selector") != selector.__name__)
                or info.get("build_block_lr_multiplier", 1.0) != build_block_scale
                or info["training"] != totals
                or (
                    fresh
                    and epoch > 2
                    and info.get("training_blocks") != totals_by_block
                )
                or info["parent"] != prev
                or info.get("fix_spread", False) != fix_spread
                or info["source"] != control["source"]
            ):
                raise ValueError("checkpoint mismatch")
            parent = dest
            continue
        start = monotonic()
        model, opt = restore(parent)
        if reset_build_momentum and epoch == 1:
            from v912_momentum import clear_first_moment

            if parent != SOURCE:
                raise ValueError("expected original rollout weights")
            removed = clear_first_moment(model.base.head_ooc, opt)
        grad, rank = ranking(
            model,
            active_menus,
            0.8,
            select_pairs=selector,
            replay=epoch > 1,
            fix_spread=fix_spread,
            relative_rank=relative_rank,
            pair_masks=masks.get(batch),
            weighted=weighted_rank,
            focus_top=focus_top,
            center_kinds=center_kinds,
            detach_spread=detach_spread,
        )
        stats = ppo(
            model,
            groups,
            0.8,
            suffix_temperature=4.0,
            tail=tail,
            fixed_bias=fixed_bias,
            reward_spread=reward_spread,
            all_rewards=dense,
            replay=epoch > 1,
        )
        if batch == "A" and not tail:
            if (
                any(
                    stats[k] != control["ppo"][k]
                    for k in ("draws", "heated_draws", "weight")
                )
                or rank["pairs"] != counts["A"]
                or (
                    boss_pool == "peak" and rank["pairs"] != control["ranking"]["pairs"]
                )
            ):
                raise ValueError("PPO sample or ranks changed")
        elif (
            abs(stats["weight"] - control["ppo"]["weight"]) > 1e-3
            or stats["heated_draws"] != sum(len(items) for items in dense.values())
            or rank["pairs"] != comparison_count(active_menus)
        ):
            raise ValueError("batch mass or comparisons changed")
        info = {
            key: control[key]
            for key in (
                "source",
                "alpha",
                "build_lam",
                "suffix_temperature",
                "all_suffix_rewards",
                "training",
                "rank_alpha",
                "build_head_lr_multiplier",
                "pair_selector",
                "calibration",
            )
        }
        info.update(
            epoch=epoch,
            parent=prev,
            ppo=stats,
            ranking=rank,
            gradient=merge(
                model,
                opt,
                grad,
                head_scale=SCALE,
                block_scale=build_block_scale,
                diagnostic_rank=diagnostic_rank,
                private_rank=private_rank,
            ),
            menu_after=post_menu(model, menus),
        )
        if alternate is not None:
            info.update(
                batch=batch,
                training=totals,
                training_A=totals_by_block["A"],
                pairs_A=counts["A"],
            )
        if combat_lam != 0.95:
            info["combat_lam"] = combat_lam
        if eight_repeats:
            info.update(
                ranking_repeats=8,
                rank_grid_sha256=rank_hash,
                pair_selector=selector.__name__,
            )
        if weighted_rank:
            info["weighted_rank"] = True
        if joint_win_rank:
            info["joint_win_rank"] = True
        if focus_top:
            info["focus_top"] = True
        if center_kinds:
            info["center_kinds"] = True
        if detach_spread:
            info["detach_spread"] = True
        if fresh and epoch > 2:
            info["training_blocks"] = totals_by_block.copy()
        if tail:
            info["tail"] = True
        if fixed_bias:
            info["fixed_bias"] = True
        if diagnostic_rank:
            info["diagnostic_rank"] = True
        if private_rank:
            info["private_rank"] = True
        if confirmed_only:
            info["confirmation_sha256"] = confirmation
        if relative_rank:
            info["relative_rank"] = True
        if build_block_scale != 1:
            info["build_block_lr_multiplier"] = build_block_scale
        if reward_spread:
            info["reward_spread"] = True
        if reset_build_momentum:
            info["reset_build_momentum"] = True
            if epoch == 1:
                info["removed"] = removed
        if boss_pool != "peak":
            info["boss_pool"] = boss_pool
        if fix_spread:
            info["fix_spread"] = True
        dest.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "optimizer": opt.state_dict()},
            dest / "joint.pt",
        )
        for t, path in enumerate(weights(dest)):
            model.export(path, bool(t), f"{out.name}-epoch{epoch}")
        info.update(
            actors=list(map(digest, weights(dest))), elapsed=monotonic() - start
        )
        tmp = dest / "summary.tmp"
        tmp.write_text(json.dumps(info, indent=2, allow_nan=False))
        tmp.replace(dest / "summary.json")
        print(
            "epoch",
            epoch,
            "rank",
            rank["loss"],
            "ppo",
            stats,
            "after",
            info["menu_after"],
            "seconds",
            info["elapsed"],
            flush=True,
        )
        parent = dest
    if not done(model_dir):
        raise ValueError("checkpoint missing")


def assess(
    *,
    out=OUT,
    prev=PREV,
    name="V9.8",
    anchor="V9.7",
    rollout_folder=None,
    eval_jobs=None,
):
    model, control = out / "V9", prev / "V9"
    if not done(model) or not done(control):
        raise ValueError("missing assessment models")
    from v9_eval import matched, report
    from v94_switches import inspect
    from v95_repeat import DEST
    from v96_repeat import run
    from v97_audit import run as audit

    actors = {
        k: weights(m) for k, m in {"V8-B": PARENT, anchor: control, name: model}.items()
    }
    if not (out / "evaluated").exists():
        paths = {
            "V8-B": local_panel(PARENT, REFERENCE / "reference/V8-B"),
            anchor: local_panel(control, prev / "eval"),
            name: collect(
                out / "eval",
                actors[name],
                PANEL,
                "eval",
                4 if eval_jobs is None else eval_jobs,
            ),
        }
        if (
            len(
                {
                    json.loads((x[0][2].parent / "config.json").read_text())[1]
                    for x in paths.values()
                }
            )
            != 1
        ):
            raise ValueError("different simulators")
        report(paths, out / "paired", anchor=anchor)
        matched(actors, out / "menus.json", anchor=anchor)
        matched(actors, out / "menus-v8.json")
        inspect(control, model, out, name)
        (out / "evaluated").write_text("ok\n")
    run(
        out,
        name,
        model,
        {"V8-B": (DEST / "V8-B", PARENT), anchor: (prev / "repeat" / anchor, control)},
        anchor,
        jobs=5 if eval_jobs is None else eval_jobs,
    )
    audit(
        model,
        control,
        out,
        folder=(rollout_folder or out) / "A"
        if json.loads((model / "summary.json").read_text()).get("tail")
        else PREV,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "fit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT / "audit.json").exists():
            start = monotonic()
            if not done(MODEL):
                train()
            print("training seconds", monotonic() - start, flush=True)
            start = monotonic()
            assess()
            print("assessment seconds", monotonic() - start, flush=True)
