# Firejoy2 · Learning a reward model for SpireJoy

When two builds both win, which one would players rather play? This branch explores that question for Ironclad and Silent at A10. The [rule-based reward experiment](https://github.com/Arlene036/SpireJoy/tree/codex/spirejoy) remains the control.

**Status** · The [human gameplay dataset](spirejoy/preferences/README.md) contains 38 first-person reports from 36 videos across 13 channels. Seven statements compare experiences, including a comparison across patches. None identifies two complete, matched encounters suitable for the reward model. The turn encoder has completed simulator pretraining. The policy has received no learned reward.

[Player self-reports](spirejoy/preferences/experiences.csv) · [Review the comparisons](spirejoy/preferences/INDEX.md) · [Source register](spirejoy/preferences/sources.csv) · [Timestamp checks](spirejoy/preferences/checks.csv) · [Audit code](spirejoy/firejoy_preferences.py)

[Research design](spirejoy/V9_SOCIAL_REWARD.md) · [Pairwise scorer](spirejoy/v9_social_rm.py) · [Event audit](spirejoy/v9_social_events.py) · [Tests](spirejoy/test_v9_social.py)

## RLHF experiment

1. Collect explicit comparisons by people describing their own play. Exclude AI runs, AI reviews, comments, danmaku, audience counts and player actions. Keep single-run impressions and isolated frames separate from paired encounter outcomes.
2. Evaluate the scorer on held-out players and blinded simulator replays. Freeze it before policy training.
3. Train the build and combat towers together with PPO on simulator trajectories. Compare all legal options from the same sampled states, keeping the training budget matched to the control.

Human draft and combat decisions are never action targets. Specific cards, deck size, skips and remaining HP receive no direct reward.

## Turn encoder

The [pretraining experiment](spirejoy/firejoy_pretrain.py) asks how much of the next turn can be predicted from earlier combat effects. It uses only a copy of the simulator calibration split from the [V9 collector](https://github.com/Arlene036/SpireJoy/blob/251e233/spirejoy/v9_collect.py). No viewer reactions, human actions, card names, player HP, terminal labels or rule scores enter this experiment.

```text
[Turn 1] [Turn 2] ... [Turn t]        11 outcome counts and amounts per turn
    │                                  log1p, standardized on training data
    └─ Linear 11 → 48 + position
          │
          ├─ 2 causal Transformer blocks
          │    Q, K, V from turn states · 4 heads · 96-wide feedforward
          └─ LayerNorm → Linear 48 → 11 predicted effects for turn t+1
```

The 11 measurements cover extra draws, discards, exhausts, generated cards, energy gains and spending, automatic plays, same-turn automatic plays following discard, repeated plays of a card instance, effective player damage and damage blocked. Instance tracking is local to an encounter. The model minimizes mean squared error (MSE) over valid next-turn targets. This loss measures prediction quality only.

**Coverage** · 320 runs contained 585 recorded Act 3 boss fights. Both characters sharing a start stayed in the same split. The 192 training, 64 validation and 64 test runs yielded 2,897, 1,001 and 1,035 next-turn targets. Single-turn fights contribute no targets. Fifteen fights logged effects after the last decision round. We used the event round for these effects.

| Held-out split | Targets | Train mean MSE | Ridge MSE | Transformer MSE |
|---|---:|---:|---:|---:|
| Ironclad | 476 | 0.8418 | 0.6907 | 0.6454 |
| Silent | 559 | 0.9414 | 0.8204 | 0.8049 |
| Pooled | 1,035 | 0.8956 | 0.7607 | 0.7315 |

Ridge uses the current turn, running mean and log turn number. Across these starts the Transformer reduced MSE by 3.8% relative to ridge. On Silent, extra draws and repeated plays still had 2.9% and 4.8% higher MSE. This is one split of a calibration panel. It provides no estimate of player enjoyment, win rate improvement or transfer to video. [Full per-field results](spirejoy/results/firejoy2-pretrain.json)

**Reproduction** · The 42,203-parameter model ran for 25 epochs on one CPU thread. Epoch 18 had the lowest validation error. The run took about 2.8 seconds after simulator data collection. To reproduce, supply a local V9 calibration folder with its manifest and both characters’ compressed logs. Keep raw data and checkpoints local.

```sh
cd spirejoy
uv run --locked python firejoy_preferences.py
uv run --with torch python -m pytest -q test_v9_social.py test_firejoy_pretrain.py test_firejoy_preferences.py
uv run --with torch python firejoy_pretrain.py --data runs/firejoy2/cal
```

The resulting `runs/firejoy2/pretrain/turn_encoder.pt` contains the encoder and a forecasting head. Training a preference head requires independently verified paired outcomes, alignment between recorded and simulated effects, and evaluation on held-out players before any PPO use.

<details>
<summary>Shared V8-Fork baseline · architecture and results before RLHF</summary>

**Do broader trials change what the policy chooses?** On 128 selected A10 reward menus, all 512 legal options received two attempts from the same simulator snapshot. Of the 297 actions with less than 0.01% probability under the parent, **187 won both sampled continuations**.

**Fork-L won 76 of 96 autonomous games.** V8-Fork won 74, the parent won 71 and Instinct won 70. The two fork policies chose differently on just one of 2,054 identical reward menus. Fork-L had 45 automated highlights among its wins, one fewer than V8-Fork. The experiment provides little evidence of a new drafting style. No human decisions, ratings, card preferences, remaining HP or deck-size targets entered the objective.

[Run locally](spirejoy/README.md) · [Detailed report in Chinese](spirejoy/V8_FORK_RESULTS.md) · [Network](spirejoy/v8_model.py) · [Fork sampler](spirejoy/examples/v8_fork.rs) · [Training](spirejoy/v8_fork_train.py) · [Results](spirejoy/results/v8-fork.json)

## Public inputs and joint model

```text
PUBLIC TOKENS AT ONE DECISION                           each [ ] is one token
[Run] [Boss] [Deck A × n] [Deck B+] [Relic 1] [Potion 1] [Map] ...
[Offer 1] [Offer 2] [Offer 3] [Skip]                       build example
[Player] [Enemy 1] [Hand 1] [Hand 2] [Pile A] [Play 1→1] [End turn] ...
                           │                                combat example
   ID + category + section embeddings        Numeric stem per token
                           │                 210 fields + 48 priors
                           │                 symlog → 512 → SiLU → 256
                           └─────────────── + ───────────┘
                                            │
             ┌──── Shared encoder • 3 Transformer blocks ────┐
             │  X → RMSNorm → Linear Q, K, V from X          │
             │    → Self-attention (4 heads × 64) → Add X    │
             │  Y → RMSNorm → SwiGLU (256 → 704 → 256)       │
             │    → Add Y                                    │
             └─────────────────────┬─────────────────────────┘
                        route by decision type
                   ┌───────────────┴───────────────┐
              BUILD TOWER                     COMBAT TOWER
           Transformer block 4B             Transformer block 4C
                 RMSNorm                          RMSNorm
           ┌────────┴────────┐              ┌────────┴────────┐
         Policy             Value         Policy             Value
       z_build(a)          V_build      z_combat(a)         V_combat
           │                 │              │                 │
     PPO + fork ranking     MSE            PPO               MSE

Policy per option = Linear(SiLU(Wo·option + Ws·state + Wk·kind + b))
Value per state   = sigmoid(Linear(state))
```

This 5,907,460-parameter model shares the embedding, the first three Transformer blocks and both decision routes between Ironclad and Silent. Each decision uses one route. A token combines content and category embeddings with a numerical projection of 210 continuous fields and 48 static content features. Deck tokens distinguish public card configurations and preserve multiplicity. The two final blocks and policy heads learn together with public-state critics. No hidden draw order or cross-version tag table is used.

## Training and coverage

The parent starts from the v0.111.0 all-character Instinct policy. The fork panel has 12 training starts and four validation starts per character. An index chosen before play selects one of the first five reward menus in each act if reached. In total, **96 of 730** visited menus were selected. Siblings share the initial environment and policy random stream within a repeat. Subsequent decisions are sampled independently along each resulting path. Repeats vary policy randomness, not the underlying game start.

| Character | Split | Menus | Tried / legal | Suffixes | Low prior | Won twice at low prior | Multiple 2/2 options | Ranked menus | Pairs |
|---|---|---|---|---|---|---|---|---|---|
| Ironclad | train | 36 | 144/144 | 288 | 75 | 50 | 29 | 2 | 4 |
| Ironclad | validation | 12 | 48/48 | 96 | 22 | 18 | 11 | 2 | 4 |
| Silent | train | 36 | 144/144 | 288 | 93 | 45 | 21 | 7 | 13 |
| Silent | validation | 12 | 48/48 | 96 | 27 | 21 | 11 | 2 | 5 |

Each of the 768 terminal branches can contribute to the exploration audit. Only 17 training pairs from nine menus met the two-wins versus two-losses ranking criterion. Preassigned branches contributed 14,322 autonomous decisions from 24 suffixes to joint PPO. The forced first action never enters PPO. With terminal victory as the sole environment reward, the second update adds 0.2 times the pairwise logistic loss on build logits. The model has no signal for which of two equally successful paths a human would enjoy more.

Across the 24 initial held-out menus, the parent, PPO control, V8-Fork and Fork-N correctly ordered five of nine strict pairs. None changed the top action relative to the parent on these menus. The [coverage audit](spirejoy/results/v8-fork-coverage.json) checks selection bias by replaying all 32 parent trajectories. These sibling outcomes cannot be counted as independent full games.

### Positional coverage check

The first-five rule made 250 later menus ineligible. Fork-L samples one additional menu per parent uniformly over reached positions after the fifth reward in each act, pooled across acts. It uses only the visit counts, character and start identifier to choose a position. The policy receives no future counts or start identifier. The two panels cover 128 menus, 512 legal options and 1,024 terminal branches in total. The added training menus yielded nine more ranking pairs. Fork-L retains the same PPO gradient and applies the 0.2 ranking term to the combined training menus. In 1 of 21 training pairs where taking a card ranked higher, neither winning branch actively played a card of that name. This limits how much the outcome says about using the card. The parent and Fork-L both scored 5/10 on the combined validation pairs. See [the additional sampler](spirejoy/v8_late.py) and [training code](spirejoy/v8_late_train.py).

## Paired autonomous evaluation

Each policy plays the same 48 held-out starts per character from the beginning. Instinct is the original policy and V8-B is the parent. PPO only and V8-Fork share the same optimizer state, common first update and second PPO gradient. Fork-N is a post-hoc diagnostic that caps the weighted ranking gradient at the PPO gradient norm. Its effective coefficient was 0.00626. Fork-L expands the positional sample for ranking and keeps the original coefficient. Both checks are exploratory. All six policies play greedily without search.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Mean winning size | Under 30 / wins | Skips / menus |
|---|---|---|---|---|---|---|---|
| Ironclad | Instinct | 38/48 (79.2%) | 25/38 (65.8%) | 25/48 (52.1%) | 33.47 | 6/38 (15.8%) | 251/1053 (23.8%) |
| Ironclad | V8-B | 38/48 (79.2%) | 27/38 (71.1%) | 27/48 (56.2%) | 33.45 | 6/38 (15.8%) | 250/1040 (24.0%) |
| Ironclad | PPO only | 39/48 (81.2%) | 28/39 (71.8%) | 28/48 (58.3%) | 33.44 | 7/39 (17.9%) | 247/1030 (24.0%) |
| Ironclad | V8-Fork | 39/48 (81.2%) | 28/39 (71.8%) | 28/48 (58.3%) | 33.49 | 6/39 (15.4%) | 248/1044 (23.8%) |
| Ironclad | Fork-N | 39/48 (81.2%) | 28/39 (71.8%) | 28/48 (58.3%) | 33.36 | 7/39 (17.9%) | 248/1027 (24.1%) |
| Ironclad | Fork-L | 40/48 (83.3%) | 27/40 (67.5%) | 27/48 (56.2%) | 33.38 | 7/40 (17.5%) | 249/1047 (23.8%) |
| Silent | Instinct | 32/48 (66.7%) | 18/32 (56.2%) | 18/48 (37.5%) | 35.69 | 2/32 (6.2%) | 199/1005 (19.8%) |
| Silent | V8-B | 33/48 (68.8%) | 16/33 (48.5%) | 16/48 (33.3%) | 35.61 | 2/33 (6.1%) | 202/1003 (20.1%) |
| Silent | PPO only | 34/48 (70.8%) | 18/34 (52.9%) | 18/48 (37.5%) | 36.65 | 0/34 (0.0%) | 198/1008 (19.6%) |
| Silent | V8-Fork | 35/48 (72.9%) | 18/35 (51.4%) | 18/48 (37.5%) | 36.26 | 1/35 (2.9%) | 201/1010 (19.9%) |
| Silent | Fork-N | 32/48 (66.7%) | 18/32 (56.2%) | 18/48 (37.5%) | 37.09 | 0/32 (0.0%) | 197/1008 (19.5%) |
| Silent | Fork-L | 36/48 (75.0%) | 18/36 (50.0%) | 18/48 (37.5%) | 36.31 | 1/36 (2.8%) | 201/1024 (19.6%) |

On the same 2,054 public reward menus visited by V8-Fork, it disagreed with the parent on 11 choices, with PPO only on six and with Fork-L on one. On paired starts, the win-rate difference between V8-Fork and V8-B had a 95% percentile bootstrap interval of −4.2 to +10.4 percentage points for Ironclad and −6.3 to +14.6 for Silent. All follow-up variants share the evaluation starts. These results cannot establish a general win-rate gain.

A [highlight](spirejoy/metrics.py) flags at least one late boss burst, fast finish, long turn or exhaust sequence. The legacy exhaust detector checks some named cards and snapshots can miss the last hit. This metric is used only for evaluation. **Human enjoyment and learnability remain unmeasured.**

## Reward picks when offered

| Character | Card | Instinct | V8-B | PPO only | V8-Fork | Fork-N | Fork-L | Community |
|---|---|---|---|---|---|---|---|---|
| Ironclad | Juggling | 0/27 (0.0%) | 0/29 (0.0%) | 0/31 (0.0%) | 0/33 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 1571/14151 (11.1%) |
| Ironclad | Thrash | 0/7 (0.0%) | 0/6 (0.0%) | 0/7 (0.0%) | 0/7 (0.0%) | 0/7 (0.0%) | 0/7 (0.0%) | 2213/5572 (39.7%) |
| Ironclad | Stoke | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 9/10 (90.0%) | 2782/5602 (49.7%) |
| Ironclad | Bloodletting | 7/32 (21.9%) | 6/31 (19.4%) | 7/30 (23.3%) | 6/30 (20.0%) | 6/29 (20.7%) | 7/31 (22.6%) | 7557/13184 (57.3%) |
| Silent | Master Planner | 0/14 (0.0%) | 0/13 (0.0%) | 0/14 (0.0%) | 0/14 (0.0%) | 0/14 (0.0%) | 0/13 (0.0%) | 736/4847 (15.2%) |
| Silent | Corrosive Wave | 0/12 (0.0%) | 0/13 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 617/4748 (13.0%) |
| Silent | Grand Finale | 0/22 (0.0%) | 0/23 (0.0%) | 0/22 (0.0%) | 0/20 (0.0%) | 0/22 (0.0%) | 0/21 (0.0%) | 183/4907 (3.7%) |
| Silent | Adrenaline | 12/14 (85.7%) | 13/15 (86.7%) | 15/17 (88.2%) | 15/17 (88.2%) | 15/17 (88.2%) | 15/17 (88.2%) | 3707/4877 (76.0%) |
| Silent | Acrobatics | 20/35 (57.1%) | 20/33 (60.6%) | 19/30 (63.3%) | 20/31 (64.5%) | 19/30 (63.3%) | 21/32 (65.6%) | 4977/11060 (45.0%) |
| Silent | Prepared | 28/85 (32.9%) | 25/86 (29.1%) | 27/91 (29.7%) | 27/90 (30.0%) | 27/91 (29.7%) | 27/92 (29.3%) | 12205/32390 (37.7%) |
| Silent | Envenom | 4/13 (30.8%) | 4/13 (30.8%) | 6/13 (46.2%) | 4/12 (33.3%) | 6/13 (46.2%) | 5/14 (35.7%) | 1372/4886 (28.1%) |

[All card counts](spirejoy/results/v8-fork.csv) · [Matched state replay](spirejoy/v8_fork_replay.py) · [Community aggregation](spirejoy/community_eval.py)

Simulated offers count a card once per reward menu. The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Survival, route changes and upload selection affect these comparisons. The named probes and reference rates are read only after training.

</details>

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
