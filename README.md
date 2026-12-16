# SpireJoy V5

**Can an agent learn to assemble a deck that feels satisfying to play?** SpireJoy trains a Transformer to build decks for Ironclad and Silent in *Slay the Spire 2*. It can pick, skip, shop, remove, upgrade and select relics. A frozen Instinct policy handles combat. All training targets come from simulations.

[Source code](https://github.com/Arlene036/SpireJoy/tree/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy) · [Run locally](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/README.md) · [Network](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/v5_model.py) · [Training](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/v5_train.py) · [Full pick table](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/results/v5-paired-1000.csv) · [Benchmark data](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/results/v5-paired-1000.json)

## A10 results

Results from 1,000 paired starts per character, using one greedy run per policy and seed. The simulator and Instinct checkpoint target v0.111.0.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Cards per win | Skip rate |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Instinct | 824/1000 (82.4%) | 528/824 (64.1%) | 52.8% | 32.89 | 24.2% |
| Ironclad | V5 | 830/1000 (83.0%) | 543/830 (65.4%) | 54.3% | 33.08 | 23.5% |
| Silent | Instinct | 705/1000 (70.5%) | 282/705 (40.0%) | 28.2% | 36.26 | 18.9% |
| Silent | V5 | 696/1000 (69.6%) | 307/696 (44.1%) | 30.7% | 36.57 | 18.1% |

The paired win-rate differences versus Instinct were Ironclad +0.6 pp (-0.9 to +2.0) and Silent -0.9 pp (-2.3 to +0.5). Parentheses show 95% bootstrap intervals in percentage points.

The change in highlights per win was +4.1 points (95% interval +1.1 to +7.1) for Silent and +1.3 points (95% interval -1.3 to +4.1) for Ironclad. Silent never selected Master Planner, Corrosive Wave or Grand Finale on reward screens. Winning decks grew by 0.18 cards on average for Ironclad and 0.31 for Silent.

**Human enjoyment remains unmeasured.** The goal is for over 70% of wins to score at least 3 out of 5 in a blind review, while increasing enjoyable wins per start. The separate [highlight metric](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/metrics.py) counts a win once if an Act 2 or 3 boss fight shows a large burst, fast finish, long play sequence or exhaust chain. It can miss finishing blows and may reward a deck the player dislikes. Human learnability also requires a separate test.

## Model architecture

![Frozen Instinct, trainable two-layer set Transformer, candidate cross-attention and input tokens](https://raw.githubusercontent.com/Arlene036/SpireJoy/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/V5_ARCHITECTURE.svg)

Read from the bottom up. The construction network has **112,236 trainable parameters**. Two pre-norm blocks with four heads each let cards, relics and available actions exchange information. A candidate query reads the entire set, then a shared linear head adjusts each Instinct score. The auxiliary heads predict card use, value and eight combat events. They affect training only.

Each 656-dimensional row contains a 345-dimensional entity vector, 210 visible numerical fields, five entity and history features, eight global values and 88 mechanism and interaction features. Deck rows distinguish upgrades and enchantments and carry copy counts. Other rows include the boss, relics, potions and legal actions. Mechanic tags are partial and come from a local v0.115.0 game build. The policy cannot read future draws.

[Training manifest](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/results/v5-training.json) · [Objectives and data boundaries](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/README.md#data-boundaries-and-losses)

The model learns from 61 forked reward screens with 247 continuations, then 128 fresh PPO runs covering 4,846 build decisions. The terminal return combines victory with repeated card pairs, pace, burst, hand use and observed resource chains. No reward targets a particular card, smaller deck, skip, remaining HP or human choice frequency.

## Pick rates when offered

| Character | Card | Instinct | V5 | Community |
|---|---|---:|---:|---:|
| Ironclad | Juggling | 17/662 (2.6%) | 15/655 (2.3%) | 1571/14151 (11.1%) |
| Ironclad | Thrash | 18/303 (5.9%) | 21/311 (6.8%) | 2213/5572 (39.7%) |
| Ironclad | Stoke | 278/337 (82.5%) | 262/319 (82.1%) | 2782/5602 (49.7%) |
| Ironclad | Bloodletting | 149/613 (24.3%) | 170/614 (27.7%) | 7557/13184 (57.3%) |
| Silent | Master Planner | 0/261 (0.0%) | 0/268 (0.0%) | 736/4847 (15.2%) |
| Silent | Corrosive Wave | 0/288 (0.0%) | 0/286 (0.0%) | 617/4748 (13.0%) |
| Silent | Grand Finale | 0/257 (0.0%) | 0/261 (0.0%) | 183/4907 (3.7%) |
| Silent | Adrenaline | 216/272 (79.4%) | 216/267 (80.9%) | 3707/4877 (76.0%) |
| Silent | Acrobatics | 275/596 (46.1%) | 275/588 (46.8%) | 4977/11060 (45.0%) |
| Silent | Prepared | 623/1708 (36.5%) | 674/1705 (39.5%) | 12205/32390 (37.7%) |
| Silent | Envenom | 138/315 (43.8%) | 138/321 (43.0%) | 1372/4886 (28.1%) |

The [Spire Codex export](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) contains 494,730 records. The comparison keeps 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0 without run modifiers or abandonments. Community rates count non-shop offer entries. Simulator rates count card-reward screens containing the card. Repeated offers, player selection and differences in routes can affect these denominators. This comparison describes the sample and cannot establish mastery of a combo.

[Community aggregation](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/community_eval.py) · [Distribution statistics](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/results/v5-paired-1000.gaps.json) · [Behavior probes](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/results/v5-audit-1000.json)

## Does V5 know when to stop picking?

On the same 4,145 reward screens from the first 96 Instinct runs per character, V5 changed the top choice 95 times (2.3%). Across cards with at least 100 community offers and 20 offers per simulated policy, V5’s mean absolute pick-rate gap to Instinct was 1.2 percentage points for Ironclad and 0.8 for Silent.

A [late-game fork test](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/results/v5-late-96.json) replayed all 687 options at 170 eligible Act 3 screens. We used the first standard card reward at floor 39 or later for each of 96 starts per character. Every continuation used the same V5 policy.

| When V5 took a card | Screens |
|---|---:|
| Both taking and skipping won | 99 |
| Only taking won | 7 |
| Only skipping won | 10 |
| Both lost | 13 |

Among 79 picks of a card name previously absent from the deck, 77 were followed by a manual play of that name. In 59 of those cases, skipping also won. Playing a card is weak evidence that the deck needed it. One continuation per option cannot establish which choice is best under different draws.

[Late-game methodology](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/v5_late.py) · [Model capacity and controlled probes](https://github.com/Arlene036/SpireJoy/blob/6681efb9d2820836fe246a89fc60750a7c13b92a/spirejoy/CAPACITY.md)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
