"""Render the latest English model card from verified public aggregates."""

import csv
import json
from pathlib import Path

from v5_report import CARDS, ROLES, count, pct
from v6_report import interval


def doc(name):
    return json.loads(Path("results", f"v7-{name}.json").read_text())


def render():
    run = doc("paired-1000")
    training = doc("training")
    gap = doc("paired-1000.gaps")
    audit = doc("natural-1000")
    fixed = doc("fixed-1000")
    ablate = doc("ablate-96")
    validation = doc("reliability")["out_of_fold"]
    loss_audit = doc("loss-audit")
    if loss_audit["policy"] != run["policy"] or loss_audit["agent"] != run["agent"]:
        raise ValueError("Loss audit uses a different checkpoint or simulator")
    if not (
        training["fingerprint"] == run["policy"]
        and ablate["per_role"] == 96
        and run["per_role"]
        == audit["per_role"]
        == fixed["per_role"]
        == gap["per_role"]
        == 1000
    ):
        raise ValueError("Incomplete or mismatched panels")
    for record in (audit, fixed, run, ablate):
        if record["agent"] != training["agent"] or any(
            training["variants"][k] != record["models"][k] for k in ("v7", "v7i")
        ):
            raise ValueError("Unexpected checkpoint")
    with Path("results/v7-paired-1000.csv").open() as f:
        cards = {(r["role"], r["card"]): r for r in csv.DictReader(f)}
    tables = []
    picks = []
    ci = []
    late = []
    modes = {"instinct": "Instinct", "v7i": "V7i", "v7": "V7"}
    for c in ROLES:
        ref = run[c]["instinct"]
        for key, label in modes.items():
            r = run[c][key]
            if r["runs"] != 1000:
                raise ValueError("Incomplete runs")
            n = r["wins"]
            sizes = r["won_sizes"]
            tables.append(
                f"| {c} | {label} | {count(n, 1000)} | {count(r['highlights'], n)} | {pct(r['highlights_per_run'])} | {r['won_means']['size']:.2f} | {count(sizes['under_30'], n)} |"
            )
            if key == "instinct":
                continue
            pair = run[c][key + "_vs_instinct"]
            cols = [
                interval(r[m] - ref[m], pair[b])
                for m, b in [
                    ("rate", "paired_bootstrap95"),
                    ("highlights_per_win", "highlight_per_win_delta95"),
                    ("highlights_per_run", "highlight_per_run_delta95"),
                ]
            ]
            ci.append(f"| {c} | {label} | {' | '.join(cols)} |")
            l = fixed[c]["late"][key]
            late.append(
                f"| {c} | {label} | {l['menus']} | {count(l['all_win_take'], l['all_win'])} | {l['take_win_skip_loss']} | {l['take_loss_skip_win']} |"
            )
        for k in CARDS[c]:
            r = cards[c, k]
            cols = [
                count(int(r[m + "_taken"]), int(r[m + "_offered"]))
                for m in (*modes, "community")
            ]
            picks.append(
                f"| {c} | {k.replace('_', ' ').title()} | {' | '.join(cols)} |"
            )

    def total(field):
        return sum(training["counts"][c][field] for c in ROLES)

    def changes(key):
        return sum(fixed[c]["changes"][key] for c in ROLES)

    def planner(k):
        stats = audit["Silent"][k]["contexts"]

        def fmt(group):
            r = stats.get("planner_by_discard/" + group, {})
            return count(r.get("picks", 0), r.get("offers", 0))

        return f"{fmt('below_10pct')} below 10% discard density and {fmt('at_least_10pct')} at or above 10%"

    errors = training["held"]["mean_squared_errors"]
    return f"""# SpireJoy V7

SpireJoy studies whether an agent can build a distinctive deck and still win in Slay the Spire 2. **Ironclad and Silent use one shared policy.** The agent ranks each card and skip by comparing alternative simulated futures during training. A frozen combat policy plays the fights.

[Run locally](spirejoy/README.md) · [Architecture](spirejoy/V7_ARCHITECTURE.svg) · [Model](spirejoy/v7_model.py) · [Training](spirejoy/v7_train.py) · [Evaluation](spirejoy/v7_eval.py) · [Full card table](spirejoy/results/v7-paired-1000.csv) · [Analysis in Chinese](spirejoy/V7_RESULTS.md)

## Ascension 10 results

Each policy plays the same 1,000 starts per character. **V7i** scores rewards independently of Instinct action logits at decision time. **V7** adds a bounded contribution from Instinct. Both use the same weights, simulator and greedy combat. This is a reused regression panel. It measures one trained checkpoint.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Mean cards per win | Wins under 30 cards |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(tables)}

A [highlight](spirejoy/metrics.py) is a win with a burst, quick finish, long chain or exhaust sequence in a late boss fight. Some terminal actions are missing from the logs. **Human enjoyment and learnability are unmeasured.** The goal is for more than 70% of wins to receive a blind rating of at least 3/5 and for enjoyable wins per start to beat Instinct. Rule-based highlights cannot certify that goal.

Changes from Instinct in percentage points with paired 95% bootstrap intervals over starts. These intervals exclude variation across training runs.

| Character | Policy | Win rate | Highlights per win | Highlights per start |
|---|---|---:|---:|---:|
{chr(10).join(ci)}

[Paired results](spirejoy/results/v7-paired-1000.json) · [96-start controls](spirejoy/results/v7-ablate-96.json) · [Behavior audit](spirejoy/results/v7-natural-1000.json)

## Architecture and training

[Six illustrated pages with Chinese notes](spirejoy/output/pdf/SpireJoy-V7.pdf) · [LaTeX source](spirejoy/V7_MODEL.tex) · [All 57 tokens in one decision](spirejoy/V7_TOKENS.png)

![V7 draft Transformer, frozen and trainable layers, decision scores and loss](spirejoy/V7_ARCHITECTURE.svg)

Read from the bottom. The builder uses 656 features per visible token, plus section and action-type embeddings. It sees the concrete deck, upgrades, modifiers, copies, relics, potions, boss, resources, recorded history and legal actions. The 32-dimensional effect block uses the same monotone length compression on every reward-screen token.

In the example, 31 cards form 22 groups with matching identity, upgrade and modifier. The final four tokens are three offers and skip. The model projects those four contextual rows into queries, projects all 57 rows into keys and uses all 57 rows unchanged as values. Each result is combined with its own candidate and their elementwise product. A shared linear layer maps the 144 numbers back to 48 per choice.

Two frozen four-head blocks encode the public state. Candidate cross-attention and auxiliary predictions supply part of each 168-dimensional action row. A trainable four-head Transformer compares all options and learns centered returns, survival, engine activity and burst potential. The construction policy has {training["parameters"]:,} parameters. The final fit updates {training["trainable"]:,}. Frozen Instinct handles combat, including discard selection.

The final fit uses **{training["train"]["menus"]} simulated menus and {total("new_arms") + total("legacy_arms"):,} continuations**. At {total("new_menus")} menus it tries every legal action under both greedy and randomized follow-up play. It also uses {total("legacy_menus")} early menus with one continuation per option. Every menu contributes once. The objective rewards wins with productive chains, repeated pairs, hand use and damage. There are no bonuses for specific cards, small decks, skipping, remaining HP or matching human choices. Ratings and community records stay outside training.

### What the loss actually trains

![Four loss terms, their motivations and the difference between training and action selection](spirejoy/V7_LOSS.svg)

The [objective](spirejoy/v7_objective.py) fits a centered gain G and three forecasts F. The decision combines G with a frozen draft score D and, optionally, a bounded reference R. The loss never sees that sum. The binary highlight tag is for evaluation only. Both the training proxy and the tag emphasize damage and play volume. Neither establishes whether a player likes the build.

On fixed Instinct menus the median range of D was about ten times that of G for both roles. Among menus where G alone ranked skip first, V7i ultimately took a card on {loss_audit["Ironclad"]["skips"]["all"]["gain_skip_overruled"]}/{loss_audit["Ironclad"]["skips"]["all"]["gain_favors_skip"]} Ironclad and {loss_audit["Silent"]["skips"]["all"]["gain_skip_overruled"]}/{loss_audit["Silent"]["skips"]["all"]["gain_favors_skip"]} Silent menus. These reversals measure how scores combine. They do not tell us which choice was better. [Loss and skip audit](spirejoy/results/v7-loss-audit.json) · [Worked examples in Chinese](spirejoy/V7_OBJECTIVE.md)

On {training["held"]["menus"]} held-out menus the mean squared error of predicted within-menu return differences was {errors["margin"]:.5f}. Predicting zero differences gave {errors["null_margin"]:.5f}. This check measures a single changed decision followed by the data-collection policy. The simulator and weights target v0.111.0. Partial rule features come from local v0.115.0 mechanics and may differ across versions.

Five-fold validation grouped by start on {validation["menus"]} training menus also found no clear predictive gain. The learned adjustment scored {validation["model_mse"]:.5f} against {validation["null_mse"]:.5f} for zero. Treat this checkpoint as experimental.

[Training manifest](spirejoy/results/v7-training.json) · [Losses and data boundaries](spirejoy/README.md#data-boundaries-and-losses) · [Branch collector](spirejoy/v7_data.py) · [Reliability checks](spirejoy/results/v7-reliability.json)

A [96-start paired control](spirejoy/results/v7-unit-96.json) replaces compression with unit-length scaling of each nonzero rule vector and refits the action layer. On starts both policies won, the mean deck size changed by −0.03 cards for Ironclad and +0.20 for Silent. The control does not establish a reduction in deck size.

## Picks when offered

| Character | Card | Instinct | V7i | V7 | Community |
|---|---|---:|---:|---:|---:|
{chr(10).join(picks)}

[Spire Codex]({gap["source"]}) supplied {gap["community_records"]:,} records. The comparison uses {gap["Ironclad"]["n"]:,} Ironclad and {gap["Silent"]["n"]:,} Silent standard solo A10 runs on v0.111.0 without modifiers or abandonment. Community denominators count non-shop offers. Simulated denominators count reward screens offering the card. Duplicate offers, route selection, survival and upload selection affect the comparison.

[Full distributions](spirejoy/results/v7-paired-1000.gaps.json) · [Aggregation code](spirejoy/community_eval.py)

## Does the agent respond to context?

Silent picked Master Planner at {planner("v7i")} with V7i. With V7 the corresponding rates were {planner("v7")}. These are descriptive splits, with no density cutoff in the policy.

On {changes("screens"):,} common Instinct menus the learned adjustment changed the best action {changes("v7base_to_v7")} times with the bounded prior and {changes("v6norm_to_v7i")} times without it. We also scored fixed Act 3 menus on floor 39 or later with every alternative already played out. Each has one continuation per option under the same follow-up policy. The last two columns count menus where the model took a card and the two choices led to different outcomes.

| Character | Policy | Menus | Took a card when every option won | Only taking won | Only skipping won |
|---|---|---:|---:|---:|---:|
{chr(10).join(late)}

[Fixed-state comparisons](spirejoy/results/v7-fixed-1000.json) · [Audit code](spirejoy/v7_audit.py)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
"""


if __name__ == "__main__":
    Path("../README.md").write_text(render())
