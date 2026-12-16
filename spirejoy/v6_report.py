"""Render the current model card from public simulation aggregates."""

import csv
import json
from pathlib import Path

from v5_report import CARDS, ROLES, count, pct


def read(label):
    return Path("results", f"v6-{label}")


def doc(label):
    return json.loads(read(label + ".json").read_text())


def interval(diff, bounds):
    lo, hi = bounds
    return f"{100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def render():
    panel = doc("paired-1000")
    gaps = doc("paired-1000.gaps")
    trained = doc("training")
    scale = doc("scales")
    audit = doc("audit-1000")
    late = doc("late-96")
    n = panel["per_role"]
    if not (
        trained["fingerprint"] == scale["source"] == panel["models"]["v6"]
        and panel["policy"]
        == scale["policy"]
        == audit["models"]["v6r"]
        == late["policy"]
        and n == gaps["per_role"] == audit["per_role"] == 1000
    ):
        raise ValueError("Inconsistent report input")
    with read("paired-1000.csv").open() as f:
        cards = {(r["role"], r["card"]): r for r in csv.DictReader(f)}
    table = []
    effects = []
    picks = []
    for c in ROLES:
        a, b = panel[c]["instinct"], panel[c]["v6r"]
        for label, v in (("Instinct", a), ("V6-R", b)):
            if v["runs"] != n:
                raise ValueError("Missing starts")
            table.append(
                f"| {c} | {label} | {count(v['wins'], n)} | {count(v['highlights'], v['wins'])} | {pct(v['highlights_per_run'])} | {v['won_means']['size']:.2f} | {pct(v['skip'])} |"
            )
        pair = panel[c]["v6r_vs_instinct"]
        change = [
            interval(b[metric] - a[metric], pair[ci])
            for metric, ci in [
                ("rate", "paired_bootstrap95"),
                ("highlights_per_win", "highlight_per_win_delta95"),
                ("highlights_per_run", "highlight_per_run_delta95"),
            ]
        ]
        effects.append(f"| {c} | {' | '.join(change)} |")
        for name in CARDS[c]:
            row = cards[c, name]
            vals = [
                count(int(row[k + "_taken"]), int(row[k + "_offered"]))
                for k in ("instinct", "v6r", "community")
            ]
            picks.append(
                f"| {c} | {name.replace('_', ' ').title()} | {' | '.join(vals)} |"
            )
    fixed = [audit[c]["fixed"]["changes"]["v6r"] for c in ROLES]
    flips = sum(r["changes"] for r in fixed)
    menus = sum(r["screens"] for r in fixed)
    changes = sum(r["card_to_card"] for r in fixed)

    def total(field):
        return sum(late[c].get(field, 0) for c in ROLES)

    planner = audit["Silent"]["v6r"]["contexts"]

    def pick(group):
        row = planner["planner_by_discard/" + group]
        return count(row["picks"], row["offers"])

    def community_gap(role):
        return f"{gaps[role]['mean_absolute_gap_to_community']['v6r'] * 100:.1f}"

    batches = trained["ppo"]
    return f"""# SpireJoy V6-R

**Can a deck-building agent find satisfying ways to win?** SpireJoy plays Ironclad and Silent in an offline Slay the Spire 2 simulator. A trainable Transformer makes construction decisions. Frozen Instinct plays the fights. All training signals come from simulations.

[Run locally](spirejoy/README.md) · [Model](spirejoy/v6_model.py) · [Training](spirejoy/v6_train.py) · [Scoring](spirejoy/v6_scale.py) · [Full pick table](spirejoy/results/v6-paired-1000.csv) · [Benchmark](spirejoy/results/v6-paired-1000.json) · [Detailed analysis in Chinese](spirejoy/V6_RESULTS.md)

## Ascension 10

Each character played 1,000 identical starting seeds per policy with greedy actions. The simulator and the Instinct checkpoint target game version 0.111.0. Each start counts once, including losses.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Cards per win | Skip rate |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

Silent recorded 47 more highlight wins and 72 fewer wins overall than Instinct. Of the 541 starts both won, Silent produced a highlight exclusively under V6-R on 133 starts and exclusively under Instinct on 66. Ironclad recorded 14 fewer highlight wins and 50 fewer wins overall. Winning decks grew for both characters.

**Human enjoyment and learnability remain unmeasured.** A [highlight](spirejoy/metrics.py) is a win containing an Act 2 or 3 boss fight with a burst, quick finish, long play sequence or exhaust chain. The final action can be missing. The metric may count wins that a person finds dull or miss ones they enjoy. The goal requires more than 70% of wins to earn at least 3/5 in blind review, with more enjoyable wins per start than Instinct.

Paired changes versus Instinct, in percentage points. Brackets show 95% bootstrap intervals across starting seeds. These intervals do not capture variation across training runs.

| Character | Win rate | Highlights per win | Highlights per start |
|---|---:|---:|---:|
{chr(10).join(effects)}

## Network and inputs

![Frozen Instinct branch, two pre-norm Transformer blocks, candidate cross-attention, auxiliary heads and input shapes](spirejoy/V6_ARCHITECTURE.svg)

Read from the bottom up. Each of the N visible tokens carries 656 features, plus section and action-kind embeddings. The rows include the player state, deck with upgrade and modifier groups and counts, boss, relics, potions and legal options. Features include entity identity, structured rules, simulated effects, numerical fields, observed history and resource interactions. The local v0.115.0 effect extraction has partial coverage and a version mismatch with the simulator.

The **{trained["parameters"]:,}-parameter** builder uses two 48-wide Transformer blocks with four attention heads each. Each action queries the contextual tokens and gets a scalar score. Auxiliary heads predict usage, outcome and combat events. Instinct plays combat, including discard selection.

The builder starts with random weights. Warm-up uses {trained["warm"]["forks"]} simulated menus with {trained["warm"]["arms"]} continuations and {trained["warm"]["aux"]:,} auxiliary examples. PPO then uses {sum(r["episodes"] for r in batches)} new runs and {sum(r["decisions"] for r in batches):,} construction decisions. The terminal return combines wins with repeatable card pairs, pace, burst, hand use and resource chains. Human decisions and ratings, community frequencies and explicit rewards for individual cards, skipping or small decks are excluded.

On **card rewards**, the model learns during PPO without frozen action scores or reference KL. For evaluation, the frozen contribution is scaled to {scale["pooled"]["ratio"]:.2%} of its standard compressed value. This is the ratio of the two median score ranges across {scale["pooled"]["menus"]:,} warm-up menus. Shopping, removals, upgrades and relic choices retain their full reference contribution.

[Training manifest](spirejoy/results/v6-training.json) · [Score calibration](spirejoy/results/v6-scales.json) · [Losses and data boundaries](spirejoy/README.md#data-boundaries-and-losses)

## Picks when offered

| Character | Card | Instinct | V6-R | Community |
|---|---|---:|---:|---:|
{chr(10).join(picks)}

[Spire Codex]({gaps["source"]}) provided {gaps["community_records"]:,} records. The evaluation keeps {gaps["Ironclad"]["n"]:,} Ironclad and {gaps["Silent"]["n"]:,} Silent standard solo A10 runs on v0.111.0 without modifiers or abandonment. Simulator denominators count reward menus offering a card. Community denominators count non-shop offers, so duplicate entries and selection effects may matter. This sample does not represent every player.

For cards with at least 100 community offers and 20 offers per evaluated policy, the unweighted mean absolute gap from community pick rates is {community_gap("Ironclad")} percentage points for Ironclad and {community_gap("Silent")} for Silent. [Distribution statistics](spirejoy/results/v6-paired-1000.gaps.json) · [Aggregation code](spirejoy/community_eval.py)

## Does the policy adapt to the deck?

Across {menus:,} [fixed reward menus](spirejoy/results/v6-audit-1000.json) from 96 Instinct starts per character, the policy changed the top choice {flips:,} times ({pct(flips / menus)}), including {changes:,} switches between cards. On its own trajectories Silent picked Master Planner {pick("below_10pct")} with fewer than 10% discard-tagged cards in the deck and {pick("at_least_10pct")} at or above that threshold. This split is descriptive. A pick alone cannot show that the agent built a working engine.

A [late-game fork](spirejoy/results/v6-late-96.json) rolled out all {total("arms")} options at {total("menus")} eligible Act 3 menus, using the first standard card reward from floor 39 onward. On {total("took")} menus the model took a card. Taking and skipping both won in {total("take_win_skip_win")} of those cases. Only taking won in {total("take_win_skip_loss")}, only skipping won in {total("take_loss_skip_win")}, and both lost in {total("take_loss_skip_loss")}. One continuation per option gives limited evidence about whether a deck needs another card.

[Evaluation code](spirejoy/v6_eval.py) · [Late-game method](spirejoy/v5_late.py)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
"""


if __name__ == "__main__":
    print(render(), end="")
