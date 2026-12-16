# SpireJoy V6-R

**Can a deck-building agent find satisfying ways to win?** SpireJoy plays Ironclad and Silent in an offline Slay the Spire 2 simulator. A trainable Transformer makes construction decisions. Frozen Instinct plays the fights. All training signals come from simulations.

[Source code](https://github.com/Arlene036/SpireJoy/tree/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy) · [Run locally](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/README.md) · [Model](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/v6_model.py) · [Training](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/v6_train.py) · [Scoring](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/v6_scale.py) · [Full pick table](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/results/v6-paired-1000.csv) · [Benchmark](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/results/v6-paired-1000.json) · [Detailed analysis in Chinese](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/V6_RESULTS.md)

## Ascension 10

Each character played 1,000 identical starting seeds per policy with greedy actions. The simulator and the Instinct checkpoint target game version 0.111.0. Each start counts once, including losses.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Cards per win | Skip rate |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Instinct | 824/1000 (82.4%) | 528/824 (64.1%) | 52.8% | 32.89 | 24.2% |
| Ironclad | V6-R | 774/1000 (77.4%) | 514/774 (66.4%) | 51.4% | 34.94 | 15.4% |
| Silent | Instinct | 705/1000 (70.5%) | 282/705 (40.0%) | 28.2% | 36.26 | 18.9% |
| Silent | V6-R | 633/1000 (63.3%) | 329/633 (52.0%) | 32.9% | 37.21 | 16.4% |

Silent recorded 47 more highlight wins and 72 fewer wins overall than Instinct. Of the 541 starts both won, Silent produced a highlight exclusively under V6-R on 133 starts and exclusively under Instinct on 66. Ironclad recorded 14 fewer highlight wins and 50 fewer wins overall. Winning decks grew for both characters.

**Human enjoyment and learnability remain unmeasured.** A [highlight](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/metrics.py) is a win containing an Act 2 or 3 boss fight with a burst, quick finish, long play sequence or exhaust chain. The final action can be missing. The metric may count wins that a person finds dull or miss ones they enjoy. The goal requires more than 70% of wins to earn at least 3/5 in blind review, with more enjoyable wins per start than Instinct.

Paired changes versus Instinct, in percentage points. Brackets show 95% bootstrap intervals across starting seeds. These intervals do not capture variation across training runs.

| Character | Win rate | Highlights per win | Highlights per start |
|---|---:|---:|---:|
| Ironclad | -5.0 [-7.9, -2.1] | +2.3 [-2.0, +6.6] | -1.4 [-5.2, +2.4] |
| Silent | -7.2 [-10.3, -4.1] | +12.0 [+7.4, +16.6] | +4.7 [+1.4, +8.1] |

## Network and inputs

![Frozen Instinct branch, two pre-norm Transformer blocks, candidate cross-attention, auxiliary heads and input shapes](https://raw.githubusercontent.com/Arlene036/SpireJoy/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/V6_ARCHITECTURE.svg)

Read from the bottom up. Each of the N visible tokens carries 656 features, plus section and action-kind embeddings. The rows include the player state, deck with upgrade and modifier groups and counts, boss, relics, potions and legal options. Features include entity identity, structured rules, simulated effects, numerical fields, observed history and resource interactions. The local v0.115.0 effect extraction has partial coverage and a version mismatch with the simulator.

The **112,236-parameter** builder uses two 48-wide Transformer blocks with four attention heads each. Each action queries the contextual tokens and gets a scalar score. Auxiliary heads predict usage, outcome and combat events. Instinct plays combat, including discard selection.

The builder starts with random weights. Warm-up uses 61 simulated menus with 247 continuations and 5,238 auxiliary examples. PPO then uses 128 new runs and 3,497 construction decisions. The terminal return combines wins with repeatable card pairs, pace, burst, hand use and resource chains. Human decisions and ratings, community frequencies and explicit rewards for individual cards, skipping or small decks are excluded.

On **card rewards**, the model learns during PPO without frozen action scores or reference KL. For evaluation, the frozen contribution is scaled to 20.31% of its standard compressed value. This is the ratio of the two median score ranges across 1,438 warm-up menus. Shopping, removals, upgrades and relic choices retain their full reference contribution.

[Training manifest](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/results/v6-training.json) · [Score calibration](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/results/v6-scales.json) · [Losses and data boundaries](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/README.md#data-boundaries-and-losses)

## Picks when offered

| Character | Card | Instinct | V6-R | Community |
|---|---|---:|---:|---:|
| Ironclad | Juggling | 17/662 (2.6%) | 212/647 (32.8%) | 1571/14151 (11.1%) |
| Ironclad | Thrash | 18/303 (5.9%) | 11/289 (3.8%) | 2213/5572 (39.7%) |
| Ironclad | Stoke | 278/337 (82.5%) | 251/315 (79.7%) | 2782/5602 (49.7%) |
| Ironclad | Bloodletting | 149/613 (24.3%) | 59/600 (9.8%) | 7557/13184 (57.3%) |
| Silent | Master Planner | 0/261 (0.0%) | 0/261 (0.0%) | 736/4847 (15.2%) |
| Silent | Corrosive Wave | 0/288 (0.0%) | 0/290 (0.0%) | 617/4748 (13.0%) |
| Silent | Grand Finale | 0/257 (0.0%) | 0/272 (0.0%) | 183/4907 (3.7%) |
| Silent | Adrenaline | 216/272 (79.4%) | 235/259 (90.7%) | 3707/4877 (76.0%) |
| Silent | Acrobatics | 275/596 (46.1%) | 234/609 (38.4%) | 4977/11060 (45.0%) |
| Silent | Prepared | 623/1708 (36.5%) | 1122/1632 (68.8%) | 12205/32390 (37.7%) |
| Silent | Envenom | 138/315 (43.8%) | 124/281 (44.1%) | 1372/4886 (28.1%) |

[Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) provided 494,730 records. The evaluation keeps 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0 without modifiers or abandonment. Simulator denominators count reward menus offering a card. Community denominators count non-shop offers, so duplicate entries and selection effects may matter. This sample does not represent every player.

For cards with at least 100 community offers and 20 offers per evaluated policy, the unweighted mean absolute gap from community pick rates is 21.3 percentage points for Ironclad and 19.6 for Silent. [Distribution statistics](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/results/v6-paired-1000.gaps.json) · [Aggregation code](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/community_eval.py)

## Does the policy adapt to the deck?

Across 4,145 [fixed reward menus](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/results/v6-audit-1000.json) from 96 Instinct starts per character, the policy changed the top choice 916 times (22.1%), including 500 switches between cards. On its own trajectories Silent picked Master Planner 0/146 (0.0%) with fewer than 10% discard-tagged cards in the deck and 0/115 (0.0%) at or above that threshold. This split is descriptive. A pick alone cannot show that the agent built a working engine.

A [late-game fork](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/results/v6-late-96.json) rolled out all 668 options at 167 eligible Act 3 menus, using the first standard card reward from floor 39 onward. On 131 menus the model took a card. Taking and skipping both won in 97 of those cases. Only taking won in 9, only skipping won in 9, and both lost in 16. One continuation per option gives limited evidence about whether a deck needs another card.

[Evaluation code](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/v6_eval.py) · [Late-game method](https://github.com/Arlene036/SpireJoy/blob/d9919e8326bb61632710972d546a748d636c4eaf/spirejoy/v5_late.py)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
