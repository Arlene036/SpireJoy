"""Render a current-model README from public aggregates. No model imports."""

import argparse
import csv
import json
from pathlib import Path

ROLES = ("Ironclad", "Silent")
CARDS = {
    "Ironclad": ("JUGGLING", "THRASH", "STOKE", "BLOODLETTING"),
    "Silent": (
        "MASTER_PLANNER",
        "CORROSIVE_WAVE",
        "GRAND_FINALE",
        "ADRENALINE",
        "ACROBATICS",
        "PREPARED",
        "ENVENOM",
    ),
}


def pct(x):
    return f"{x:.1%}" if x is not None else "—"


def count(a, b):
    return f"{a}/{b} ({pct(a / b)})" if b else "—"


def render(n):
    path = Path(f"results/v5-paired-{n}")
    panel = json.loads(path.with_suffix(".json").read_text())
    cv = json.loads(path.with_suffix(".gaps.json").read_text())
    train = json.loads(Path("results/v5-training.json").read_text())
    if (
        train["fingerprint"] != panel["policy"]
        or n != panel["per_role"]
        or n != cv["per_role"]
    ):
        raise ValueError("Mixed report inputs")
    with path.with_suffix(".csv").open() as f:
        cards = {(r["role"], r["card"]): r for r in csv.DictReader(f)}
    cells = []
    picks = []
    for c in ROLES:
        for m in ("instinct", "v5"):
            a = panel[c][m]
            if a["runs"] != n:
                raise ValueError("Missing runs")
            cells.append(
                f"| {c} | {'Instinct' if m == 'instinct' else 'V5'} | {count(a['wins'], n)} | {count(a['highlights'], a['wins'])} | {pct(a['highlights_per_run'])} | {a['won_means']['size']:.2f} | {pct(a['skip'])} |"
            )
        for k in CARDS[c]:
            r = cards[c, k]
            values = [
                count(int(r[m + "_taken"]), int(r[m + "_offered"]))
                for m in ("instinct", "v5", "community")
            ]
            picks.append(
                f"| {c} | {k.replace('_', ' ').title()} | {' | '.join(values)} |"
            )
    effect = []
    for c in ROLES:
        diff = panel[c]["v5_vs_instinct"]
        lo, hi = diff["paired_bootstrap95"]
        effect.append(
            f"{c} {100 * diff['rate_difference']:+.1f} pp ({100 * lo:+.1f} to {100 * hi:+.1f})"
        )
    decisions = sum(b["decisions"] for b in train["ppo"])
    run_count = sum(b["episodes"] for b in train["ppo"])

    def ratio_interval(c):
        lo, hi = panel[c]["v5_vs_instinct"]["highlight_per_win_delta95"]
        d = (
            panel[c]["v5"]["highlights_per_win"]
            - panel[c]["instinct"]["highlights_per_win"]
        )
        return (
            f"{100 * d:+.1f} points (95% interval {100 * lo:+.1f} to {100 * hi:+.1f})"
        )

    missed = [
        name
        for name in ("MASTER_PLANNER", "CORROSIVE_WAVE", "GRAND_FINALE")
        if int(cards["Silent", name]["v5_taken"]) == 0
    ]
    names = [k.title().replace("_", " ") for k in missed]
    missed_text = (
        "Silent never selected "
        + (", ".join(names[:-1]) + " or " + names[-1] if len(names) > 1 else names[0])
        + " on reward screens. "
        if missed
        else ""
    )
    leaderboard = "\n".join(cells)
    dist = "\n".join(picks)
    interim = "Interim results from the first " if n < 1000 else "Results from "
    late = json.loads(Path("results/v5-late-96.json").read_text())
    audit = json.loads(Path(f"results/v5-audit-{n}.json").read_text())
    if late["policy"] != panel["policy"] or audit["models"]["v5"] != panel["policy"]:
        raise ValueError("Mixed diagnostics")

    def total(key):
        return sum(late[c][key] for c in ROLES)

    fixed = [audit[c]["fixed"]["changes"]["v5"] for c in ROLES]
    changes = sum(row["changes"] for row in fixed)
    screens = sum(row["screens"] for row in fixed)
    return f"""# SpireJoy V5

**Can an agent learn to assemble a deck that feels satisfying to play?** SpireJoy trains a Transformer to build decks for Ironclad and Silent in *Slay the Spire 2*. It can pick, skip, shop, remove, upgrade and select relics. A frozen Instinct policy handles combat. All training targets come from simulations.

[Run locally](spirejoy/README.md) · [Network](spirejoy/v5_model.py) · [Training](spirejoy/v5_train.py) · [Full pick table](spirejoy/{path}.csv) · [Benchmark data](spirejoy/{path}.json)

## A10 results

{interim}{n:,} paired starts per character, using one greedy run per policy and seed. The simulator and Instinct checkpoint target v0.111.0.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Cards per win | Skip rate |
|---|---|---:|---:|---:|---:|---:|
{leaderboard}

The paired win-rate differences versus Instinct were {" and ".join(effect)}. Parentheses show 95% bootstrap intervals in percentage points.

The change in highlights per win was {ratio_interval("Silent")} for Silent and {ratio_interval("Ironclad")} for Ironclad. {missed_text}Winning decks grew by {panel["Ironclad"]["v5"]["won_means"]["size"] - panel["Ironclad"]["instinct"]["won_means"]["size"]:.2f} cards on average for Ironclad and {panel["Silent"]["v5"]["won_means"]["size"] - panel["Silent"]["instinct"]["won_means"]["size"]:.2f} for Silent.

**Human enjoyment remains unmeasured.** The goal is for over 70% of wins to score at least 3 out of 5 in a blind review, while increasing enjoyable wins per start. The separate [highlight metric](spirejoy/metrics.py) counts a win once if an Act 2 or 3 boss fight shows a large burst, fast finish, long play sequence or exhaust chain. It can miss finishing blows and may reward a deck the player dislikes. Human learnability also requires a separate test.

## Model architecture

![Frozen Instinct, trainable two-layer set Transformer, candidate cross-attention and input tokens](spirejoy/V5_ARCHITECTURE.svg)

Read from the bottom up. The construction network has **{train["parameters"]:,} trainable parameters**. Two pre-norm blocks with four heads each let cards, relics and available actions exchange information. A candidate query reads the entire set, then a shared linear head adjusts each Instinct score. The auxiliary heads predict card use, value and eight combat events. They affect training only.

Each 656-dimensional row contains a 345-dimensional entity vector, 210 visible numerical fields, five entity and history features, eight global values and 88 mechanism and interaction features. Deck rows distinguish upgrades and enchantments and carry copy counts. Other rows include the boss, relics, potions and legal actions. Mechanic tags are partial and come from a local v0.115.0 game build. The policy cannot read future draws.

[Training manifest](spirejoy/results/v5-training.json) · [Objectives and data boundaries](spirejoy/README.md#data-boundaries-and-losses)

The model learns from {train["warm"]["forks"]} forked reward screens with {train["warm"]["arms"]} continuations, then {run_count} fresh PPO runs covering {decisions:,} build decisions. The terminal return combines victory with repeated card pairs, pace, burst, hand use and observed resource chains. No reward targets a particular card, smaller deck, skip, remaining HP or human choice frequency.

## Pick rates when offered

| Character | Card | Instinct | V5 | Community |
|---|---|---:|---:|---:|
{dist}

The [Spire Codex export]({cv["source"]}) contains {cv["community_records"]:,} records. The comparison keeps {cv["Ironclad"]["n"]:,} Ironclad and {cv["Silent"]["n"]:,} Silent standard solo A10 runs on v0.111.0 without run modifiers or abandonments. Community rates count non-shop offer entries. Simulator rates count card-reward screens containing the card. Repeated offers, player selection and differences in routes can affect these denominators. This comparison describes the sample and cannot establish mastery of a combo.

[Community aggregation](spirejoy/community_eval.py) · [Distribution statistics](spirejoy/{path}.gaps.json) · [Behavior probes](spirejoy/results/v5-audit-{n}.json)

## Does V5 know when to stop picking?

On the same {screens:,} reward screens from the first {audit["fixed_per_role"]} Instinct runs per character, V5 changed the top choice {changes} times ({pct(changes / screens)}). Across cards with at least 100 community offers and 20 offers per simulated policy, V5’s mean absolute pick-rate gap to Instinct was {100 * cv["Ironclad"]["mean_absolute_gap_to_instinct"]["v5"]:.1f} percentage points for Ironclad and {100 * cv["Silent"]["mean_absolute_gap_to_instinct"]["v5"]:.1f} for Silent.

A [late-game fork test](spirejoy/results/v5-late-96.json) replayed all {total("arms")} options at {total("menus")} eligible Act 3 screens. We used the first standard card reward at floor 39 or later for each of {late["per_role"]} starts per character. Every continuation used the same V5 policy.

| When V5 took a card | Screens |
|---|---:|
| Both taking and skipping won | {total("take_win_skip_win")} |
| Only taking won | {total("take_win_skip_loss")} |
| Only skipping won | {total("take_loss_skip_win")} |
| Both lost | {total("take_loss_skip_loss")} |

Among {total("new_name")} picks of a card name previously absent from the deck, {total("new_name_played")} were followed by a manual play of that name. In {total("new_name_played_both_win")} of those cases, skipping also won. Playing a card is weak evidence that the deck needed it. One continuation per option cannot establish which choice is best under different draws.

[Late-game methodology](spirejoy/v5_late.py) · [Model capacity and controlled probes](spirejoy/CAPACITY.md)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    print(render(args.count), end="")
