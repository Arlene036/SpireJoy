# SpireJoy V7

SpireJoy studies whether an agent can build a distinctive deck and still win in Slay the Spire 2. **Ironclad and Silent use one shared policy.** The agent ranks each card and skip by comparing alternative simulated futures during training. A frozen combat policy plays the fights.

[Source code](https://github.com/Arlene036/SpireJoy/tree/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy) · [Run locally](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/README.md) · [Architecture](https://raw.githubusercontent.com/Arlene036/SpireJoy/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/V7_ARCHITECTURE.svg) · [Model](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/v7_model.py) · [Training](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/v7_train.py) · [Evaluation](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/v7_eval.py) · [Full card table](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-paired-1000.csv) · [Analysis in Chinese](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/V7_RESULTS.md)

## Ascension 10 results

Each policy plays the same 1,000 starts per character. **V7i** scores rewards independently of Instinct action logits at decision time. **V7** adds a bounded contribution from Instinct. Both use the same weights, simulator and greedy combat. This is a reused regression panel. It measures one trained checkpoint.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Mean cards per win | Wins under 30 cards |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Instinct | 824/1000 (82.4%) | 528/824 (64.1%) | 52.8% | 32.89 | 164/824 (19.9%) |
| Ironclad | V7i | 412/1000 (41.2%) | 246/412 (59.7%) | 24.6% | 37.02 | 11/412 (2.7%) |
| Ironclad | V7 | 704/1000 (70.4%) | 464/704 (65.9%) | 46.4% | 35.41 | 40/704 (5.7%) |
| Silent | Instinct | 705/1000 (70.5%) | 282/705 (40.0%) | 28.2% | 36.26 | 23/705 (3.3%) |
| Silent | V7i | 329/1000 (32.9%) | 202/329 (61.4%) | 20.2% | 37.86 | 8/329 (2.4%) |
| Silent | V7 | 540/1000 (54.0%) | 295/540 (54.6%) | 29.5% | 37.35 | 10/540 (1.9%) |

A [highlight](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/metrics.py) is a win with a burst, quick finish, long chain or exhaust sequence in a late boss fight. Some terminal actions are missing from the logs. **Human enjoyment and learnability are unmeasured.** The goal is for more than 70% of wins to receive a blind rating of at least 3/5 and for enjoyable wins per start to beat Instinct. Rule-based highlights cannot certify that goal.

Changes from Instinct in percentage points with paired 95% bootstrap intervals over starts. These intervals exclude variation across training runs.

| Character | Policy | Win rate | Highlights per win | Highlights per start |
|---|---|---:|---:|---:|
| Ironclad | V7i | -41.2 [-44.6, -37.7] | -4.4 [-9.9, +1.3] | -28.2 [-31.9, -24.3] |
| Ironclad | V7 | -12.0 [-15.1, -9.0] | +1.8 [-2.7, +6.2] | -6.4 [-10.3, -2.5] |
| Silent | V7i | -37.6 [-41.0, -34.1] | +21.4 [+15.7, +27.3] | -8.0 [-11.1, -4.8] |
| Silent | V7 | -16.5 [-19.9, -13.2] | +14.6 [+9.6, +19.7] | +1.3 [-2.2, +4.8] |

[Paired results](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-paired-1000.json) · [96-start controls](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-ablate-96.json) · [Behavior audit](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-natural-1000.json)

## Architecture and training

[Six illustrated pages with Chinese notes](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/output/pdf/SpireJoy-V7.pdf) · [LaTeX source](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/V7_MODEL.tex) · [All 57 tokens in one decision](https://raw.githubusercontent.com/Arlene036/SpireJoy/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/V7_TOKENS.png)

![V7 draft Transformer, frozen and trainable layers, decision scores and loss](https://raw.githubusercontent.com/Arlene036/SpireJoy/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/V7_ARCHITECTURE.svg)

Read from the bottom. The builder uses 656 features per visible token, plus section and action-type embeddings. It sees the concrete deck, upgrades, modifiers, copies, relics, potions, boss, resources, recorded history and legal actions. The 32-dimensional effect block uses the same monotone length compression on every reward-screen token.

In the example, 31 cards form 22 groups with matching identity, upgrade and modifier. The final four tokens are three offers and skip. The model projects those four contextual rows into queries, projects all 57 rows into keys and uses all 57 rows unchanged as values. Each result is combined with its own candidate and their elementwise product. A shared linear layer maps the 144 numbers back to 48 per choice.

Two frozen four-head blocks encode the public state. Candidate cross-attention and auxiliary predictions supply part of each 168-dimensional action row. A trainable four-head Transformer compares all options and learns centered returns, survival, engine activity and burst potential. The construction policy has 128,463 parameters. The final fit updates 16,227. Frozen Instinct handles combat, including discard selection.

The final fit uses **281 simulated menus and 1,740 continuations**. At 153 menus it tries every legal action under both greedy and randomized follow-up play. It also uses 128 early menus with one continuation per option. Every menu contributes once. The objective rewards wins with productive chains, repeated pairs, hand use and damage. There are no bonuses for specific cards, small decks, skipping, remaining HP or matching human choices. Ratings and community records stay outside training.

### What the loss actually trains

![Four loss terms, their motivations and the difference between training and action selection](https://raw.githubusercontent.com/Arlene036/SpireJoy/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/V7_LOSS.svg)

The [objective](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/v7_objective.py) fits a centered gain G and three forecasts F. The decision combines G with a frozen draft score D and, optionally, a bounded reference R. The loss never sees that sum. The binary highlight tag is for evaluation only. Both the training proxy and the tag emphasize damage and play volume. Neither establishes whether a player likes the build.

On fixed Instinct menus the median range of D was about ten times that of G for both roles. Among menus where G alone ranked skip first, V7i ultimately took a card on 291/357 Ironclad and 194/326 Silent menus. These reversals measure how scores combine. They do not tell us which choice was better. [Loss and skip audit](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-loss-audit.json) · [Worked examples in Chinese](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/V7_OBJECTIVE.md)

On 31 held-out menus the mean squared error of predicted within-menu return differences was 0.00943. Predicting zero differences gave 0.00922. This check measures a single changed decision followed by the data-collection policy. The simulator and weights target v0.111.0. Partial rule features come from local v0.115.0 mechanics and may differ across versions.

Five-fold validation grouped by start on 153 training menus also found no clear predictive gain. The learned adjustment scored 0.01109 against 0.01104 for zero. Treat this checkpoint as experimental.

[Training manifest](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-training.json) · [Losses and data boundaries](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/README.md#data-boundaries-and-losses) · [Branch collector](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/v7_data.py) · [Reliability checks](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-reliability.json)

A [96-start paired control](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-unit-96.json) replaces compression with unit-length scaling of each nonzero rule vector and refits the action layer. On starts both policies won, the mean deck size changed by −0.03 cards for Ironclad and +0.20 for Silent. The control does not establish a reduction in deck size.

## Picks when offered

| Character | Card | Instinct | V7i | V7 | Community |
|---|---|---:|---:|---:|---:|
| Ironclad | Juggling | 17/662 (2.6%) | 349/573 (60.9%) | 157/624 (25.2%) | 1571/14151 (11.1%) |
| Ironclad | Thrash | 18/303 (5.9%) | 8/244 (3.3%) | 10/311 (3.2%) | 2213/5572 (39.7%) |
| Ironclad | Stoke | 278/337 (82.5%) | 56/267 (21.0%) | 186/312 (59.6%) | 2782/5602 (49.7%) |
| Ironclad | Bloodletting | 149/613 (24.3%) | 7/533 (1.3%) | 37/605 (6.1%) | 7557/13184 (57.3%) |
| Silent | Master Planner | 0/261 (0.0%) | 23/213 (10.8%) | 0/253 (0.0%) | 736/4847 (15.2%) |
| Silent | Corrosive Wave | 0/288 (0.0%) | 13/236 (5.5%) | 0/273 (0.0%) | 617/4748 (13.0%) |
| Silent | Grand Finale | 0/257 (0.0%) | 0/230 (0.0%) | 0/264 (0.0%) | 183/4907 (3.7%) |
| Silent | Adrenaline | 216/272 (79.4%) | 204/211 (96.7%) | 239/242 (98.8%) | 3707/4877 (76.0%) |
| Silent | Acrobatics | 275/596 (46.1%) | 178/485 (36.7%) | 231/557 (41.5%) | 4977/11060 (45.0%) |
| Silent | Prepared | 623/1708 (36.5%) | 1373/1453 (94.5%) | 1242/1562 (79.5%) | 12205/32390 (37.7%) |
| Silent | Envenom | 138/315 (43.8%) | 12/220 (5.5%) | 91/255 (35.7%) | 1372/4886 (28.1%) |

[Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) supplied 494,730 records. The comparison uses 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0 without modifiers or abandonment. Community denominators count non-shop offers. Simulated denominators count reward screens offering the card. Duplicate offers, route selection, survival and upload selection affect the comparison.

[Full distributions](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-paired-1000.gaps.json) · [Aggregation code](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/community_eval.py)

## Does the agent respond to context?

Silent picked Master Planner at 14/106 (13.2%) below 10% discard density and 9/107 (8.4%) at or above 10% with V7i. With V7 the corresponding rates were 0/128 (0.0%) below 10% discard density and 0/125 (0.0%) at or above 10%. These are descriptive splits, with no density cutoff in the policy.

On 4,145 common Instinct menus the learned adjustment changed the best action 133 times with the bounded prior and 182 times without it. We also scored fixed Act 3 menus on floor 39 or later with every alternative already played out. Each has one continuation per option under the same follow-up policy. The last two columns count menus where the model took a card and the two choices led to different outcomes.

| Character | Policy | Menus | Took a card when every option won | Only taking won | Only skipping won |
|---|---|---:|---:|---:|---:|
| Ironclad | V7i | 86 | 60/65 (92.3%) | 6 | 4 |
| Ironclad | V7 | 86 | 53/65 (81.5%) | 6 | 2 |
| Silent | V7i | 81 | 35/47 (74.5%) | 4 | 7 |
| Silent | V7 | 81 | 37/47 (78.7%) | 4 | 8 |

[Fixed-state comparisons](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/results/v7-fixed-1000.json) · [Audit code](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/spirejoy/v7_audit.py)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
