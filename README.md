# SpireJoy · Soft Draft

A shared Transformer learns to build decks and play fights for Ironclad and Silent. A terminal score measures burst, cycling and combinations in two final boss fights. A separate readout lets us explore underused choices at card rewards while preserving the initial action order. The model trains exclusively on simulator trajectories.

[Study in Chinese](spirejoy/SOFT.md) · [All measurements](spirejoy/results/soft.json) · [Human play](spirejoy/SOFT_VIDEO.md) · [Terminal reward](spirejoy/pulse_reward.py) · [Joint PPO](spirejoy/soft_fit.py) · [Evaluation](spirejoy/soft_report.py)

## Results

**Keep Instinct as the reference.** The exploratory rule policy (T=8) recorded 16 high scores in 64 wins, or 25.0%. The matched win-only policy reached 15 in 68 wins and Instinct reached 21 in 74 wins. No policy cleared the 70% target. The estimated improvement over the matched control is too uncertain to establish an advantage.

Each of five policies played the same 48 fresh opening indices per character in solo A10 v0.111.0. All chose the highest-scoring legal option. Instinct is the upstream baseline. Within each initial scale, the two trained policies shared trajectories, starting parameters, optimizer state and sampled decisions. This comparison isolates the choice of training reward. The scale comparison includes changes to both sampling and optimization.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 74/96 (77.1%) | 21/74 (28.4%) | 21/96 (21.9%) | 37 · 13 | 37 · 8 |
| T=1 win | 64/96 (66.7%) | 16/64 (25.0%) | 16/96 (16.7%) | 38 · 12 | 26 · 4 |
| T=1 rule | 64/96 (66.7%) | 18/64 (28.1%) | 18/96 (18.8%) | 37 · 12 | 27 · 6 |
| T=8 win | 68/96 (70.8%) | 15/68 (22.1%) | 15/96 (15.6%) | 40 · 13 | 28 · 2 |
| T=8 rule | 64/96 (66.7%) | 16/64 (25.0%) | 16/96 (16.7%) | 33 · 9 | 31 · 7 |

The T=8 rule policy's difference in high scores per start was **+1.0 [-6.2, +9.4]** percentage points against T=8 win only and **-5.2 [-15.6, +5.2]** against Instinct. Brackets give paired 95% bootstrap intervals over opening indices, keeping both characters together. They omit training variance. A high score means a win above or at the 75th percentile of independent calibration wins from 160 starts per character. Cutoffs are 0.7694 for Ironclad and 0.7559 for Silent. The cutoff only enters reporting. Player enjoyment and learnability remain unmeasured.

## Network

Each bracket is one example token. The model uses the current public observation with visible resources, upgrades, enchantments, relics, potions and legal targets. The same weights serve both characters. Q, K and V are projections of the current tokens. The critic outputs are training-only.

```text
                    Shared public-state Transformer · 5,908,231 parameters

BUILD     [Run] [Boss] [Deck A ×2] [Deck B+] [Relic] [Potion] [Map] ...
          [Offer A] [Offer B] [Offer C] [Skip]
COMBAT    [Run] [Player] [Enemy 1] [Hand A] [Hand B] [Pile C] [Power] ...
          [Play A → Enemy 1] [Play B] [End turn]

                Per visible token, including each legal option
          ID / category / section         210 numeric + 48 prior slots
               embeddings                  symlog → 512 → SiLU → 256
                    └───────────────── add ──────────────────┘
                                        │
                              [x₀] [x₁] ... [xₙ]   d = 256
                                        │
               ┌─────── Shared Transformer block × 3 ────────┐
               │ U = RMSNorm(X)                              │
               │ Q = U Wq         K = U Wk         V = U Wv  │
               │ Y = X + SelfAttention(Q,K,V)   4 heads × 64 │
               │ Z = Y + SwiGLU(RMSNorm(Y))  256 → 704 → 256 │
               └────────────────────────┬────────────────────┘
                                        │
                           Route by public decision type
                   ┌────────────────────┴────────────────────┐
             BUILD TOWER                               COMBAT TOWER
          Block 4B → RMSNorm                       Block 4C → RMSNorm
            │            │                           │            │
    [options] [state]  [state]               [options] [state]  [state]
            │            │                           │            │
    Build policy MLP   V_W, V_J              Combat policy MLP  V_W, V_J
       SiLU · 256      MSE loss                  SiLU · 256      MSE loss
            │                                        │
     Select ONE readout                         Combat readout
    ┌───────┴─────────┐                           256 → 1
  Reward menu    Other build                         │
    256 → 1        256 → 1                     Legal softmax
   w₀ = w / T     w₀ = w                            │
    └───────┬─────────┘                          Combat PPO
        Legal softmax
            │
     Build PPO + menu fork loss
```

The policy combines the candidate, state and action type in a shared hidden layer. Only the final scalar projection for card rewards is separate. Copying the build readout and dividing its 256 weights and bias by T leaves the ranking intact at initialization. All parameters can then update. T is applied once, before training. Inference does not divide again.

## Terminal reward

Human gameplay informed the hypotheses. No ratings, player decisions, comments or community pick rates enter training. The reward has no trainable parameters. It ignores card names, player HP, deck size, skips, raw action counts and policy scores.

Each Act III boss fight yields seven signals on [0,1]. B is peak damage, C is linked damage, U is productive reuse of a redrawn card instance, A is early linked damage, F is consecutive linked damage, P is the strongest two-turn conversion of resources into damage and spent block, and D requires a second non-overlapping conversion window. The scorer combines 65% of the higher fight and 35% of the lower fight on each axis.

```text
burst = 0.80 B + 0.20 P
cycle = 0.45 U + 0.35 P + 0.20 D
combo = 0.50 P + 0.25 C + 0.15 F + 0.10 A
s     = calibrate(character, [burst, cycle, combo])
S     = 0.70 max(s) + 0.10 sum(s)
R     = W × (0.20 + 0.80 S)         where W = 1 on a win, 0 on a loss
```

Each style uses [frozen interpolation points](spirejoy/results/pulse-knots.json) mapping calibration quantiles 10%, 50% and 90% to 0.15, 0.50 and 0.85. The endpoints stay at 0 and 1. The matched control receives W. Both use undiscounted Monte Carlo advantages, PPO with a ratio clipped to [0.8, 1.2], a weighted value MSE coefficient of 0.5 and normalized entropy coefficient of 0.002. The auxiliary build loss favors actions in proportion to their centered return across legal alternatives. [Equations](spirejoy/SOFT.md)

## Training and transfer

T=8 was the smallest of 1, 2, 4, 6, 8, 12 and 16 for which at least half of each character's original training menus assigned more than 1% to every option. The scale affects all options equally. At T=1 the stochastic collector took 2 of 1,443 choices with original probability below 1%. At T=8 it took 269 of 1,372. Main-run wins fell from 54 to 40 out of 64 during collection.

At each scale, one uniformly sampled menu per run was branched into every legal option, including skip. The 64 main runs per scale yielded 260 and 258 continuations respectively. Each forced choice contributes to a centered terminal-return loss. Only autonomous decisions enter PPO. Each arm used three Adam updates on 3,840 decisions balanced across characters, towers and main versus continuation paths. The readout learning rate was 0.0012 and the other parameters used 0.00012.

On 2,054 historical public menus the two T=8 policies differed on 21 first choices. On a separate 87-menu diagnostic with four continuations per option under a fixed parent, 19 alternatives across 16 menus beat the parent pick in at least three streams with a mean reward advantage of at least 0.1. The T=8 rule policy reduced the gap to one of these alternatives and selected none. These are exploratory comparisons, subject to noise and to the continuation policy. [Recheck the comparisons](spirejoy/soft_report.py)

A [separate video-inspired audit](spirejoy/soft_window.py) detected manual hand processing followed by damage during play of an extra draw, with positive energy throughout the observed sequence. Repetition across turns in one final fight occurred in eight Silent wins under T=8 rule versus four under T=8 win. For Ironclad, the counts were seven versus eleven. Only three of those eight Silent wins exceeded the high-score cutoff. This diagnostic uses timestamps, cannot establish causation, and does not enter training.

## Draft distribution

Counts show picks per offered reward menu. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. Different routes expose each policy to different menus. These counts are reporting only.

| Card | Community | Instinct | T=1 win | T=1 rule | T=8 win | T=8 rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 2/41 (4.9%) | 2/35 (5.7%) | 2/34 (5.9%) | 2/34 (5.9%) | 1/36 (2.8%) |
| THRASH | 2213/5572 (39.7%) | 1/4 (25.0%) | 1/6 (16.7%) | 2/7 (28.6%) | 2/6 (33.3%) | 2/7 (28.6%) |
| STOKE | 2782/5602 (49.7%) | 14/17 (82.4%) | 10/13 (76.9%) | 9/13 (69.2%) | 10/14 (71.4%) | 10/14 (71.4%) |
| BLOODLETTING | 7557/13184 (57.3%) | 13/38 (34.2%) | 9/35 (25.7%) | 9/37 (24.3%) | 11/37 (29.7%) | 14/44 (31.8%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/14 (0.0%) | 0/9 (0.0%) | 0/8 (0.0%) | 0/8 (0.0%) | 0/12 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/18 (0.0%) | 0/13 (0.0%) | 0/18 (0.0%) | 0/12 (0.0%) | 0/16 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/16 (0.0%) | 0/9 (0.0%) | 0/10 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) |
| ADRENALINE | 3707/4877 (76.0%) | 10/15 (66.7%) | 9/13 (69.2%) | 11/16 (68.8%) | 11/16 (68.8%) | 10/13 (76.9%) |
| ACROBATICS | 4977/11060 (45.0%) | 15/35 (42.9%) | 16/34 (47.1%) | 12/27 (44.4%) | 13/35 (37.1%) | 15/36 (41.7%) |
| PREPARED | 12205/32390 (37.7%) | 25/75 (33.3%) | 21/70 (30.0%) | 21/71 (29.6%) | 30/74 (40.5%) | 30/74 (40.5%) |
| ENVENOM | 1372/4886 (28.1%) | 8/18 (44.4%) | 8/17 (47.1%) | 8/14 (57.1%) | 9/15 (60.0%) | 9/17 (52.9%) |

## Reproduction

Use the [local setup and V8-B checkpoint](spirejoy/README.md#local-setup) with solo A10 v0.111.0. Run from the spirejoy directory with empty output directories. Keep the calibration knots fixed. The fixed-state diagnostics require the [historical public screens](spirejoy/README.md#run-the-four-update-diagnostic) generated by v8_fork.py. All source clips, individual trajectories and checkpoints remain local.

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python v9_collect.py
uv run --locked python pulse_fit.py collect --jobs 4
uv run --locked python soft_trial.py parity --jobs 4
uv run --locked --with torch python soft_fit.py collect --jobs 4
uv run --locked --with torch python soft_fit.py cold
uv run --locked --with torch python soft_fit.py soft
for label in instinct cold_win cold_pulse soft_win soft_pulse
do
  uv run --locked python soft_trial.py "$label" --jobs 4
done
uv run --locked python replica_probe.py collect --jobs 4
uv run --locked --with torch python soft_probe.py
uv run --locked python soft_report.py > runs/soft/report.json
uv run --locked --with torch python -m pytest -q test_soft.py
```

### Run one game

`soft_play.py` verifies the three exports against the checkpoint manifest. The Rust simulator routes reward menus through draft.e2ew. Omitting that file from a manual command would use the regular build readout for reward menus. Both characters use the same checkpoint. These weights are for the simulator.

```sh
uv run --locked python soft_play.py Silent 96830000
uv run --locked python soft_play.py Ironclad 96830000 --folder runs/soft/soft_win --full
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
