# SpireJoy V5

**Can an agent learn to assemble a deck that feels satisfying to play?** SpireJoy trains a Transformer to build decks for Ironclad and Silent in *Slay the Spire 2*. It can pick, skip, shop, remove, upgrade and select relics. A frozen Instinct policy handles combat. All training targets come from simulations.

[Source code](https://github.com/Arlene036/SpireJoy/tree/d263379866ea898084f36b209481ab23728d1755/spirejoy) · [Run locally](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/README.md) · [Network](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/v5_model.py) · [Training](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/v5_train.py) · [Full pick table](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/results/v5-paired-96.csv) · [Benchmark data](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/results/v5-paired-96.json)

## A10 results

Interim results from the first 96 paired starts per character, using one greedy run per policy and seed. The simulator and Instinct checkpoint target v0.111.0.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Cards per win | Skip rate |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Instinct | 80/96 (83.3%) | 53/80 (66.2%) | 55.2% | 33.70 | 22.8% |
| Ironclad | V5 | 80/96 (83.3%) | 48/80 (60.0%) | 50.0% | 33.89 | 22.4% |
| Silent | Instinct | 61/96 (63.5%) | 27/61 (44.3%) | 28.1% | 36.67 | 20.0% |
| Silent | V5 | 63/96 (65.6%) | 24/63 (38.1%) | 25.0% | 37.40 | 19.0% |

The paired win-rate differences versus Instinct were Ironclad +0.0 pp (-4.2 to +4.2) and Silent +2.1 pp (-3.1 to +7.3). Parentheses show 95% bootstrap intervals in percentage points.

**Human enjoyment remains unmeasured.** The goal is for over 70% of wins to score at least 3 out of 5 in a blind review, while increasing enjoyable wins per start. The separate [highlight metric](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/metrics.py) counts a win once if an Act 2 or 3 boss fight shows a large burst, fast finish, long play sequence or exhaust chain. It can miss finishing blows and may reward a deck the player dislikes. Human learnability also requires a separate test.

## Model architecture

![Frozen Instinct, trainable two-layer set Transformer, candidate cross-attention and input tokens](https://raw.githubusercontent.com/Arlene036/SpireJoy/d263379866ea898084f36b209481ab23728d1755/spirejoy/V5_ARCHITECTURE.svg)

Read from the bottom up. The construction network has **112,236 trainable parameters**. Two pre-norm blocks with four heads each let cards, relics and available actions exchange information. A candidate query reads the entire set, then a shared linear head adjusts each Instinct score. The auxiliary heads predict card use, value and eight combat events. They affect training only.

Each 656-dimensional row contains a 345-dimensional entity vector, 210 visible numerical fields, five entity and history features, eight global values and 88 mechanism and interaction features. Deck rows distinguish upgrades and enchantments and carry copy counts. Other rows include the boss, relics, potions and legal actions. Mechanic tags are partial and come from a local v0.115.0 game build. The policy cannot read future draws.

[Training manifest](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/results/v5-training.json) · [Objectives and data boundaries](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/README.md#data-boundaries-and-losses)

The model learns from 61 forked reward screens with 247 continuations, then 128 fresh PPO runs covering 4,846 build decisions. The terminal return combines victory with repeated card pairs, pace, burst, hand use and observed resource chains. No reward targets a particular card, smaller deck, skip, remaining HP or human choice frequency.

## Pick rates when offered

| Character | Card | Instinct | V5 | Community |
|---|---|---:|---:|---:|
| Ironclad | Juggling | 4/69 (5.8%) | 3/65 (4.6%) | 1571/14151 (11.1%) |
| Ironclad | Thrash | 4/32 (12.5%) | 4/37 (10.8%) | 2213/5572 (39.7%) |
| Ironclad | Stoke | 26/29 (89.7%) | 24/28 (85.7%) | 2782/5602 (49.7%) |
| Ironclad | Bloodletting | 13/50 (26.0%) | 17/52 (32.7%) | 7557/13184 (57.3%) |
| Silent | Master Planner | 0/27 (0.0%) | 0/31 (0.0%) | 736/4847 (15.2%) |
| Silent | Corrosive Wave | 0/20 (0.0%) | 0/22 (0.0%) | 617/4748 (13.0%) |
| Silent | Grand Finale | 0/20 (0.0%) | 0/24 (0.0%) | 183/4907 (3.7%) |
| Silent | Adrenaline | 19/24 (79.2%) | 20/25 (80.0%) | 3707/4877 (76.0%) |
| Silent | Acrobatics | 21/44 (47.7%) | 18/41 (43.9%) | 4977/11060 (45.0%) |
| Silent | Prepared | 55/167 (32.9%) | 64/169 (37.9%) | 12205/32390 (37.7%) |
| Silent | Envenom | 16/36 (44.4%) | 17/35 (48.6%) | 1372/4886 (28.1%) |

The [Spire Codex export](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) contains 494,730 records. The comparison keeps 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0 without run modifiers or abandonments. Community rates count non-shop offer entries. Simulator rates count card-reward screens containing the card. Repeated offers, player selection and differences in routes can affect these denominators. This comparison describes the sample and cannot establish mastery of a combo.

[Community aggregation](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/community_eval.py) · [Distribution statistics](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/results/v5-paired-96.gaps.json) · [Behavior probes](https://github.com/Arlene036/SpireJoy/blob/d263379866ea898084f36b209481ab23728d1755/spirejoy/results/v5-audit-96.json)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
