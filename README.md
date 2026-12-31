# SpireJoy · Scratch 113

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. A directed knowledge graph changes how the policy ranks offered cards. A separate rule model evaluates observed battles at run end. Both heroes share weights. The project trains from random initialization without author policy weights, human gameplay decisions or player ratings.

**Research checkpoint.** On 1,000 paired A10 starts per hero the 128-batch staged actor clears Act 1 in 127 Ironclad and 50 Silent runs, compared with 64 and 22 under victory only. At 176 batches, Fork clears Act 1 in 192 and 102 runs, against 206 and 113 for the matched Focus control. Neither completes a natural run. The conditional share of high-joy victories is undefined. These scores use a rule proxy for enjoyment. Focus remains the research reference. The live advisor is unchanged.

[Technical report](spirejoy/GRAPH113.md) · [Protocol](spirejoy/GRAPH113_PLAN.md) · [A10 results](spirejoy/results/graph113.json) · [Training audit](spirejoy/results/graph113-training.json) · [Draft choices](spirejoy/results/graph113-choices.json) · [Combat transfer](spirejoy/results/graph113-transfer.json)

## Architecture

~~~text
One bracket = one token. Build and Combat are separate decision snapshots.

 BUILD   [Run] [Boss] [Deck pool] [Relic pool] [Deck card × count] [Relic]
         [Deck card+] [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT  [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
         [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE  [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 State includes hero, act and contextual resources.
 Card tokens carry entity ID, location and available state such as upgrades.
 Take tokens also receive the matching deck multiplicity divided by five.

        Section + ID + categorical embeddings + optional pooled IDs
                                     +
        210 numeric fields and 48 static features per token
                   symlog → Linear(48) → SiLU → Linear(32)
                                     │
                  [x0] [x1] [x2] ... [xn]   width 32
                                     │
                   Shared Transformer block 1
                       ╱                           ╲
          Build Transformer block 2B       Combat Transformer block 2C
                       │                           │
                    RMSNorm                     RMSNorm
                       │                           │
         Score each legal build option     Score each legal combat action
               ╱             ╲                     │
        Take mass, skip    Rank cards        Search offset
              │            + graph bias            │
              │            softmax(T=.35)        softmax
              ╰──────────────┘                     │
            [P(A)] [P(B+)] [P(C)] [P(skip)]     [P(X)] [P(Y)] ...

 EACH BLOCK   U = RMSNorm(X)           Q = UWq    K = UWk    V = UWv
              Y = X + SelfAttention(Q,K,V)         two heads of width 16
              H = Y + SwiGLU(RMSNorm(Y))           32 → 80 → 32
 EACH HEAD    one logit per action, using the option, state and action kind
              score = wᵀ SiLU(Wo h_option + Ws h_state + Wk e_kind + b) + c

 MAP         [Run] [Boss] [Deck cards ...] [Relics ...] [Route A] [Route B]
 CAMP        [Run] [Boss] [Deck cards ...] [Relics ...] [Rest] [Smith] ...
               └─ Copy of the build encoder, blocks 1 + 2B and action head
                  Rank each legal option with paired simulated outcomes
                  Freeze this copy during joint updates on other decisions

 TRAINING     Paired self-play → joint PPO and legal-action ranking
              Draft forks → card ranking and relative value of stopping
              Online fight wins → teacher T=1.0 → full KL + play-only KL
              Offline self-play → 96 updates per batch, both wins and losses
              Blend   [Act 1] [Act 2 or 3] → shared block + combat block
              Focus   [Act 1] [new Act 2]  → shared block + combat block
              Fork    [same Focus samples] + outcome ranking every 4th step
                  Same hand    [action 1]   [action 2]   ... [end turn]
                                   ↓            ↓                 ↓
                  Two streams  [outcome]    [outcome]    ... [outcome]
                                   └───── consistent pairs ───────┘
                                               ↓
                             Pair loss on unassisted combat logits
                              → shared block + combat block
              Per hero   3 fresh + 5 resumed starts in a batch of 8
              Two resumed starts use Act 3 decisions
               [Act 3 draft]       [Act 3 combat]
                     ↓                    ↓
               All legal picks      All legal actions
               4 streams each       1 stream each
                      ╲                  ╱
                   Self-play to episode end
                              ↓
 INDEPENDENT    [Fight 1] ... [Fight N] → burst, links, flow, reuse
 RULE JOYRM     J = mean across fights, including the last fight
                K = top 4 clears per act, sum / 12
                              ↓
 TERMINAL       Steps 1–64          J / 2
 RETURN         Steps 65–152        (J + W) / 2
                Steps 153–176       (W + .90 K + .10 J) / 2
                Evaluation          same J and W for every actor
~~~

The graph shifts the relative scores of offered cards through their unmet requirements and available suppliers. Reordering happens inside the take distribution. The network chooses the total probability of taking a card. Turning up the graph gain leaves that total unchanged on the same menu. The card temperature at evaluation is 0.35. A graph built for v0.115.0 is mapped to a v0.111.0 simulator. Unmapped relations contribute no bias.

## Training and credit

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:152}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g113_train.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL.

The [initialization audit](spirejoy/results/graph103-origin.json) recreates 47 tensors. The [first stage](spirejoy/results/graph113-stages.json) removes the run win flag before computing policy advantages. Search can still assess local fight outcomes. The 128-batch pure win and staged references have the same batch count. The pure win policy had too little signal for a main optimizer step in its first 64 batches. The staged policy took 128 steps in that period. The comparison includes this difference in update frequency.

| Policy | Training batches | Signal or intervention |
| --- | --- | --- |
| win64, binary | 64, 128 | Full victory only |
| joy64, practice | 64, 128 | Joy only for 64 batches, then the mixed return |
| parent | 152 | Joint PPO and combat distillation |
| control | 176 | Blend, archive of early and late self-play |
| local | 176 | Focus, replace late archive with new Act 2 search distributions |
| full | 176 | Fork, add measured action pairs to Focus |

### Matched training

All three continuations use the same 152-batch parent, optimizer resets, rollout starts, streams and return. The last 24 batches have 48 online distillation steps and 96 offline steps per batch. Each offline step uses 16 early and 16 late states for each hero. The offline archive includes lost fights. The simulator's selected action is discarded. The 0.30 sampling temperature is removed before distilling the teacher distribution.

For Focus and Fork, a frozen Blend policy supplies the first 128 Act 2 entries per hero from training openings, in order of arrival by opening index. Search at those entries yields 11,667 Ironclad and 15,695 Silent multi-action combat states in Act 2. These two arms incur additional simulation cost. Focus changes both the data distribution and teacher settings. The [terminal score](spirejoy/joyrm/earned111.py) averages the best four cleared fight scores per act with zero padding. For all three arms,

$$
K=\frac{1}{12}\sum_{a=1}^3\sum_{i=1}^4 q^{\mathrm{clear}}_{a,(i)}
\qquad R_{153:176}=(W+.90 K+.10 J)/2.
$$

### Correcting search with fight outcomes

Within each of the first three Act 2 fights, one hand is selected by maximum disagreement margin before outcomes. Nonconstant search offsets are required. Each legal action is tried on two paired streams. Frozen Blend takes over without search. For the current fight, $q$ is the realized four-axis score. Keep a pair only if its margin exceeds .02 in both trials. Every fourth offline step averages four hands per hero using raw policy logits $z$. Both the shared block and combat tower receive gradients. This costs 11,018 extra simulated branches at fixed optimizer steps. The 765 training hands yield 407 informative hands and 2,983 ordered pairs, including 896 that oppose search. The outcome task does not alter the terminal return.

$$
v_{s,a,u}=\mathbf{1}_{\mathrm{clear}}(0.70+0.30q_{s,a,u}),
\qquad D_s=\{(i,j):\min_{u=1,2}(v_{s,i,u}-v_{s,j,u})>0.02\}
$$

$$
L_{\rm pair}=\mathbb{E}_{s:|D_s|>0}
\frac{1}{|D_s|}\sum_{(i,j)\in D_s}\log(1+\exp(z_j-z_i)).
$$

$$
L_{\rm replay}(t)=L_{\rm transfer}+0.08\,\mathbf{1}_{4\mid t}\,L_{\rm pair}.
$$

## Full runs from floor one

Each setting plays the same 1,000 fresh openings per hero. The intervals reflect differences across paired openings, with one training initialization. A joy win requires victory and $J\ge0.70$. A dash denotes an undefined conditional ratio. There is no human satisfaction measurement. Exit size includes deaths.

Binary and practice are the 128-batch references. Control, local and full denote Blend, Focus and Fork. A _net suffix turns off combat search. Off and boost set the Fork graph multiplier to zero or four. Save_focus and saving set combat temperature to 0.30 and increase simulated potion cost for Focus and Fork. All 15 settings, including two stage checkpoints, share 1,000 openings per hero.

| Hero | Contrast | Win-only J | Staged J | Win-only Act 1 | Staged Act 1 | Δ Act 1 | Δ Act 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | joy64 − win64 | 0.1839 | 0.2025 | 60 | 82 | +2.20 [+0.00, +4.30] | +0.10 [+0.00, +0.30] |
| Ironclad | practice − binary | 0.1852 | 0.2251 | 64 | 127 | +6.30 [+3.90, +8.90] | +0.30 [+0.00, +0.70] |
| Silent | joy64 − win64 | 0.2067 | 0.2338 | 21 | 38 | +1.70 [+0.40, +3.00] | +0.00 [+0.00, +0.00] |
| Silent | practice − binary | 0.2081 | 0.2676 | 22 | 50 | +2.80 [+1.30, +4.30] | +0.10 [+0.00, +0.30] |

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 64 | 0 | 0 | 0.0% | 0.0% | — | 0.1852 | 16.6 | 0 |
| binary | Silent | 22 | 0 | 0 | 0.0% | 0.0% | — | 0.2081 | 17.9 | 0 |
| practice | Ironclad | 127 | 3 | 0 | 0.0% | 0.0% | — | 0.2251 | 18.8 | 0 |
| practice | Silent | 50 | 1 | 0 | 0.0% | 0.0% | — | 0.2676 | 19.3 | 0 |
| parent | Ironclad | 192 | 4 | 0 | 0.0% | 0.0% | — | 0.2328 | 19.4 | 0 |
| parent | Silent | 104 | 3 | 0 | 0.0% | 0.0% | — | 0.2797 | 20.4 | 0 |
| control | Ironclad | 175 | 8 | 0 | 0.0% | 0.0% | — | 0.2293 | 19.6 | 0 |
| control | Silent | 99 | 0 | 0 | 0.0% | 0.0% | — | 0.2703 | 20.3 | 0 |
| local | Ironclad | 206 | 10 | 0 | 0.0% | 0.0% | — | 0.2367 | 20.1 | 0 |
| local | Silent | 113 | 0 | 0 | 0.0% | 0.0% | — | 0.2775 | 20.5 | 0 |
| full | Ironclad | 192 | 6 | 0 | 0.0% | 0.0% | — | 0.2320 | 19.8 | 0 |
| full | Silent | 102 | 1 | 0 | 0.0% | 0.0% | — | 0.2715 | 20.3 | 0 |
| control_net | Ironclad | 23 | 0 | 0 | 0.0% | 0.0% | — | 0.1845 | 17.1 | 0 |
| control_net | Silent | 6 | 0 | 0 | 0.0% | 0.0% | — | 0.2164 | 18.4 | 0 |
| local_net | Ironclad | 39 | 0 | 0 | 0.0% | 0.0% | — | 0.1880 | 17.3 | 0 |
| local_net | Silent | 8 | 0 | 0 | 0.0% | 0.0% | — | 0.2221 | 18.5 | 0 |
| full_net | Ironclad | 20 | 0 | 0 | 0.0% | 0.0% | — | 0.1837 | 17.1 | 0 |
| full_net | Silent | 7 | 0 | 0 | 0.0% | 0.0% | — | 0.2177 | 18.3 | 0 |
| off | Ironclad | 173 | 2 | 0 | 0.0% | 0.0% | — | 0.2280 | 19.6 | 0 |
| off | Silent | 99 | 0 | 0 | 0.0% | 0.0% | — | 0.2689 | 20.2 | 0 |
| boost | Ironclad | 208 | 7 | 0 | 0.0% | 0.0% | — | 0.2317 | 19.9 | 0 |
| boost | Silent | 105 | 0 | 0 | 0.0% | 0.0% | — | 0.2703 | 20.3 | 0 |
| save_focus | Ironclad | 258 | 11 | 0 | 0.0% | 0.0% | — | 0.2408 | 20.6 | 0 |
| save_focus | Silent | 151 | 6 | 0 | 0.0% | 0.0% | — | 0.2846 | 21.0 | 0 |
| saving | Ironclad | 242 | 14 | 0 | 0.0% | 0.0% | — | 0.2356 | 20.2 | 0 |
| saving | Silent | 131 | 3 | 0 | 0.0% | 0.0% | — | 0.2756 | 20.6 | 0 |

| Difference | Hero | Act 1 | Act 2 |
| --- | --- | --- | --- |
| practice-binary | Ironclad | +6.30 [+3.90, +8.90] | +0.30 [+0.00, +0.70] |
| practice-binary | Silent | +2.80 [+1.30, +4.30] | +0.10 [+0.00, +0.30] |
| full-parent | Ironclad | +0.00 [-2.90, +3.00] | +0.20 [-0.40, +0.80] |
| full-parent | Silent | -0.20 [-2.50, +2.10] | -0.20 [-0.60, +0.20] |
| local-control | Ironclad | +3.10 [+0.20, +5.90] | +0.20 [-0.60, +1.00] |
| local-control | Silent | +1.40 [-0.80, +3.60] | +0.00 [+0.00, +0.00] |
| full-local | Ironclad | -1.40 [-4.30, +1.30] | -0.40 [-1.10, +0.30] |
| full-local | Silent | -1.10 [-3.50, +1.20] | +0.10 [+0.00, +0.30] |
| full_net-local_net | Ironclad | -1.90 [-3.30, -0.50] | +0.00 [+0.00, +0.00] |
| full_net-local_net | Silent | -0.10 [-0.80, +0.60] | +0.00 [+0.00, +0.00] |
| full-full_net | Ironclad | +17.20 [+14.80, +19.60] | +0.60 [+0.20, +1.10] |
| full-full_net | Silent | +9.50 [+7.60, +11.50] | +0.10 [+0.00, +0.30] |
| full-off | Ironclad | +1.90 [-0.80, +4.60] | +0.40 [-0.10, +1.00] |
| full-off | Silent | +0.30 [-1.80, +2.40] | +0.10 [+0.00, +0.30] |
| boost-full | Ironclad | +1.60 [-0.40, +3.50] | +0.10 [-0.40, +0.60] |
| boost-full | Silent | +0.30 [-1.10, +1.70] | -0.10 [-0.30, +0.00] |
| saving-save_focus | Ironclad | -1.60 [-4.50, +1.40] | +0.30 [-0.60, +1.20] |
| saving-save_focus | Silent | -2.00 [-4.30, +0.30] | -0.30 [-0.80, +0.10] |
| saving-full | Ironclad | +5.00 [+2.00, +8.30] | +0.80 [+0.00, +1.60] |
| saving-full | Silent | +2.90 [+0.30, +5.60] | +0.20 [-0.20, +0.60] |

| Hero | Arm | Boss 1 seen | Act 1 | One fight in Act 2 | Boss 2 seen | Act 2 | Boss 3 seen | Wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 529 | 175 | 175 | 34 | 8 | 1 | 0 |
| Ironclad | local | 543 | 206 | 206 | 49 | 10 | 1 | 0 |
| Ironclad | full | 539 | 192 | 192 | 30 | 6 | 1 | 0 |
| Ironclad | save_focus | 586 | 258 | 257 | 48 | 11 | 5 | 0 |
| Ironclad | saving | 554 | 242 | 242 | 47 | 14 | 2 | 0 |
| Silent | control | 364 | 99 | 99 | 10 | 0 | 0 | 0 |
| Silent | local | 390 | 113 | 112 | 8 | 0 | 0 | 0 |
| Silent | full | 380 | 102 | 102 | 5 | 1 | 0 | 0 |
| Silent | save_focus | 460 | 151 | 150 | 17 | 6 | 2 | 0 |
| Silent | saving | 421 | 131 | 128 | 14 | 3 | 2 | 0 |

## Combat ranking and transfer

The first three Act 2 fights provide a diagnostic panel. Hold uses 64 previously studied openings per hero excluded from fitting. Average over pairs per hand, hands per opening and finally openings. The 95% intervals resample openings. Opposed counts pairs where search ranks the higher measured outcome lower. Top changes count hands where the unassisted action ranking changed at the top between Focus and Fork.

| Split | Hero | Hands | Rankable | Eligible openings | Opposed | Search accuracy | Blend | Focus | Fork | Fork − Focus (pp) | Top changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | Ironclad | 383 | 204 | 115 | 460/1446 | 69.6% | 63.7% | 65.7% | 67.3% | +1.56 [-0.64, +4.05] | 64 |
| train | Silent | 382 | 203 | 111 | 436/1537 | 69.1% | 67.3% | 68.4% | 69.1% | +0.73 [-0.56, +2.14] | 62 |
| hold | Ironclad | 192 | 106 | 56 | 206/761 | 68.3% | 69.7% | 69.8% | 69.5% | -0.30 [-1.67, +1.13] | 24 |
| hold | Silent | 189 | 96 | 58 | 251/798 | 66.6% | 68.6% | 70.8% | 68.9% | -1.94 [-4.00, -0.06] | 21 |

The joy subset requires both actions to clear the encounter twice. Clear requires one to clear twice and the other to lose twice. Mixed contains one of each comparison. Opposed overlaps the three subsets.

| Set | Hero | Source | Pairs | Openings | Search | Blend | Focus | Fork | Fork − Focus (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | Ironclad | joy | 976 | 99 | 63.9% | 57.5% | 59.4% | 62.5% | +3.11 [+0.37, +6.20] |
| train | Ironclad | clear | 368 | 47 | 80.2% | 71.7% | 74.1% | 75.9% | +1.80 [-3.49, +8.28] |
| train | Ironclad | mixed | 102 | 28 | 67.8% | 69.6% | 65.8% | 58.2% | -7.57 [-17.26, +0.05] |
| train | Ironclad | opposed | 460 | 84 | 0.0% | 25.2% | 23.9% | 28.9% | +5.05 [+0.26, +9.67] |
| train | Silent | joy | 963 | 99 | 63.4% | 61.4% | 63.1% | 64.4% | +1.30 [-0.42, +3.19] |
| train | Silent | clear | 444 | 52 | 88.5% | 85.8% | 85.1% | 84.9% | -0.19 [-1.95, +1.54] |
| train | Silent | mixed | 130 | 28 | 64.6% | 68.0% | 66.2% | 67.3% | +1.10 [-0.27, +3.14] |
| train | Silent | opposed | 436 | 81 | 0.0% | 22.0% | 22.0% | 26.3% | +4.37 [+0.98, +8.24] |
| hold | Ironclad | joy | 535 | 48 | 68.4% | 67.5% | 68.5% | 68.1% | -0.31 [-2.12, +1.73] |
| hold | Ironclad | clear | 141 | 18 | 76.9% | 76.8% | 77.2% | 74.4% | -2.72 [-7.29, +0.00] |
| hold | Ironclad | mixed | 85 | 13 | 70.9% | 74.7% | 77.3% | 79.0% | +1.73 [+0.00, +4.75] |
| hold | Ironclad | opposed | 206 | 40 | 0.0% | 25.4% | 25.7% | 29.1% | +3.40 [+0.66, +6.94] |
| hold | Silent | joy | 569 | 45 | 62.6% | 62.3% | 64.7% | 63.5% | -1.15 [-3.37, +0.77] |
| hold | Silent | clear | 138 | 22 | 83.1% | 86.6% | 87.8% | 85.2% | -2.58 [-6.45, +1.10] |
| hold | Silent | mixed | 91 | 18 | 73.8% | 79.7% | 79.4% | 74.9% | -4.50 [-10.98, +0.00] |
| hold | Silent | opposed | 251 | 43 | 0.0% | 24.1% | 30.4% | 29.9% | -0.46 [-8.35, +7.37] |

A post-hoc replication replays every diagnostic action on two fresh streams. Confirmed and reversed require both streams to agree by more than .02. Pairs can share hands. These labels never enter training.

| Hero | Original subset | Pairs | Confirmed | Reversed | Unresolved |
| --- | --- | --- | --- | --- | --- |
| Ironclad | all | 761 | 52.7% (401/761) | 2.4% (18/761) | 44.9% (342/761) |
| Ironclad | joy | 535 | 52.3% (280/535) | 3.0% (16/535) | 44.7% (239/535) |
| Ironclad | opposed | 206 | 41.3% (85/206) | 3.4% (7/206) | 55.3% (114/206) |
| Silent | all | 798 | 41.7% (333/798) | 1.9% (15/798) | 56.4% (450/798) |
| Silent | joy | 569 | 40.6% (231/569) | 2.5% (14/569) | 56.9% (324/569) |
| Silent | opposed | 251 | 26.7% (67/251) | 2.8% (7/251) | 70.5% (177/251) |

The following statistics use a common frozen continuation after the first choice. Top uses the best logit. Expected averages the two measured outcomes for each action using the raw probabilities at temperature one. Only ranking loss requires an informative pair. These are single-fight measures.

| Hero | Metric | Openings | Search | Blend | Focus | Fork | Fork − Focus |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | loss | 56 | 2.2251 | 1.0512 | 1.1327 | 0.8569 | -0.2759 [-0.4535, -0.1237] |
| Ironclad | top_clear | 64 | 0.8932 | 0.8932 | 0.8958 | 0.8958 | +0.0000 [+0.0000, +0.0000] |
| Ironclad | expected_clear | 64 | 0.8926 | 0.8905 | 0.8910 | 0.8897 | -0.0013 [-0.0033, +0.0001] |
| Ironclad | expected_value | 64 | 0.7234 | 0.7214 | 0.7220 | 0.7209 | -0.0011 [-0.0026, +0.0001] |
| Silent | loss | 58 | 2.0604 | 1.0411 | 1.1393 | 0.9252 | -0.2141 [-0.3693, -0.0786] |
| Silent | top_clear | 64 | 0.8073 | 0.7943 | 0.7969 | 0.7995 | +0.0026 [-0.0078, +0.0156] |
| Silent | expected_clear | 64 | 0.8073 | 0.7915 | 0.7929 | 0.7923 | -0.0006 [-0.0019, +0.0007] |
| Silent | expected_value | 64 | 0.6676 | 0.6546 | 0.6558 | 0.6552 | -0.0005 [-0.0016, +0.0006] |

### Scale control

A post-hoc diagnostic divides logits by a positive temperature. This cannot change rank. Choose a separate temperature per actor and hero on training pairs alone, then score held pairs. These temperatures have no effect on deployment or action sampling.

| Hero | Arm | Train T | Mean absolute margin | Loss | Scaled loss | Scaled Fork − Focus |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | local | 5.0 | 3.6971 | 1.1327 | 0.6155 | — |
| Ironclad | full | 4.0 | 2.6308 | 0.8569 | 0.6098 | -0.0056 [-0.0289, +0.0153] |
| Silent | local | 5.0 | 3.7384 | 1.1393 | 0.6145 | — |
| Silent | full | 3.0 | 2.5492 | 0.9252 | 0.6380 | +0.0236 [+0.0041, +0.0449] |

Once the margin scale is adjusted, the Ironclad loss difference includes zero and the Silent is worse. Raw loss reduction alone is insufficient evidence of better action choice.

Each Act 2 reset continues four times. The table below counts successful continuations separately from natural runs. Act clear counts and whole-game victories are reported separately.

| Hero | Arm | Rollouts | First | Three | Reached boss | Act 2 clear | Finished suffix | Fight mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control_net | 256 | 256 | 107 | 14 | 2 | 0 | 0.344 |
| Ironclad | local_net | 256 | 256 | 112 | 8 | 1 | 0 | 0.352 |
| Ironclad | full_net | 256 | 255 | 110 | 12 | 2 | 0 | 0.339 |
| Ironclad | control | 256 | 256 | 223 | 48 | 17 | 0 | 0.402 |
| Ironclad | local | 256 | 256 | 226 | 50 | 12 | 0 | 0.415 |
| Ironclad | full | 256 | 256 | 218 | 57 | 13 | 0 | 0.407 |
| Ironclad | save_focus | 256 | 256 | 217 | 71 | 11 | 0 | 0.406 |
| Ironclad | saving | 256 | 256 | 219 | 62 | 19 | 0 | 0.402 |
| Silent | control_net | 256 | 245 | 66 | 2 | 1 | 0 | 0.392 |
| Silent | local_net | 256 | 241 | 78 | 3 | 0 | 0 | 0.405 |
| Silent | full_net | 256 | 244 | 63 | 1 | 0 | 0 | 0.390 |
| Silent | control | 256 | 256 | 173 | 20 | 7 | 0 | 0.440 |
| Silent | local | 256 | 255 | 179 | 24 | 7 | 0 | 0.445 |
| Silent | full | 256 | 255 | 180 | 25 | 5 | 0 | 0.444 |
| Silent | save_focus | 256 | 255 | 172 | 32 | 6 | 0 | 0.443 |
| Silent | saving | 256 | 255 | 172 | 30 | 4 | 0 | 0.443 |

| Hero | Contrast | Δ first three | Δ Act 2 |
| --- | --- | --- | --- |
| Ironclad | full_net-local_net | -0.78 [-7.81, +5.86] | +0.39 [+0.00, +1.17] |
| Ironclad | full-local | -3.12 [-6.25, +0.00] | +0.39 [-2.34, +2.73] |
| Ironclad | full-full_net | +42.19 [+34.77, +49.61] | +4.30 [+1.95, +7.42] |
| Ironclad | saving-save_focus | +0.78 [-2.34, +3.92] | +3.12 [+0.00, +6.25] |
| Silent | full_net-local_net | -5.86 [-10.55, -1.17] | +0.00 [+0.00, +0.00] |
| Silent | full-local | +0.39 [-4.30, +5.08] | -0.78 [-2.34, +0.78] |
| Silent | full-full_net | +45.70 [+37.10, +54.69] | +1.95 [+0.00, +5.08] |
| Silent | saving-save_focus | +0.00 [-4.30, +3.91] | -0.78 [-2.73, +0.78] |

## Offer-conditioned choices

The [community reference](spirejoy/V8_FORK_RESULTS.md) aggregates 30,624 Ironclad and 25,772 Silent games on v0.111.0. Model fractions are picks per offer. Different routes and survival change which offers appear. Community data only enter the report.

| Card | Community | binary | practice | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 40.1% (77/192) | 56.9% (128/225) | 48.9% (111/227) | 51.0% (123/241) | 53.0% (125/236) | 35.6% (79/222) | 58.0% (130/224) |
| Juggling | 11.1% | 22.2% (44/198) | 16.3% (34/208) | 25.7% (59/230) | 22.7% (53/233) | 26.8% (64/239) | 22.8% (54/237) | 30.4% (77/253) |
| Stoke | 49.7% | 30.0% (6/20) | 32.4% (12/37) | 33.3% (12/36) | 17.8% (8/45) | 19.0% (8/42) | 13.5% (5/37) | 16.7% (9/54) |
| Thrash | 39.7% | 10.7% (3/28) | 22.4% (11/49) | 26.9% (14/52) | 25.0% (12/48) | 30.8% (16/52) | 40.0% (20/50) | 15.5% (9/58) |
| Ironclad skip | — | 24.1% (1510/6269) | 8.3% (612/7331) | 5.6% (445/7891) | 4.4% (365/8236) | 5.4% (435/8098) | 5.5% (435/7916) | 5.5% (447/8172) |
| Acrobatics | 45.0% | 34.8% (47/135) | 46.1% (71/154) | 42.9% (78/182) | 42.2% (76/180) | 39.2% (69/176) | 31.5% (57/181) | 41.2% (75/182) |
| Adrenaline | 76.0% | 9.1% (1/11) | 68.2% (15/22) | 40.0% (10/25) | 51.6% (16/31) | 50.0% (15/30) | 55.6% (15/27) | 41.9% (13/31) |
| Corrosive Wave | 13.0% | 53.8% (7/13) | 41.7% (5/12) | 50.0% (11/22) | 68.4% (13/19) | 42.9% (9/21) | 28.6% (8/28) | 50.0% (12/24) |
| Envenom | 28.1% | 44.4% (8/18) | 50.0% (12/24) | 50.0% (13/26) | 45.9% (17/37) | 37.9% (11/29) | 18.8% (6/32) | 40.0% (12/30) |
| Grand Finale | 3.7% | 29.4% (5/17) | 23.5% (4/17) | 17.6% (6/34) | 23.3% (7/30) | 12.9% (4/31) | 25.0% (8/32) | 20.7% (6/29) |
| Master Planner | 15.2% | 31.2% (5/16) | 27.3% (6/22) | 22.5% (9/40) | 37.1% (13/35) | 25.0% (9/36) | 11.1% (3/27) | 38.7% (12/31) |
| Prepared | 37.7% | 35.0% (165/472) | 59.0% (308/522) | 49.0% (288/588) | 56.3% (325/577) | 53.2% (309/581) | 44.5% (268/602) | 51.0% (295/578) |
| Silent skip | — | 23.8% (1282/5377) | 6.4% (380/5911) | 4.7% (316/6660) | 5.0% (342/6851) | 6.4% (429/6674) | 6.4% (426/6662) | 6.7% (452/6713) |

| Hero | Arm | Skip, Act 1 | Act 2 | Act 3 |
| --- | --- | --- | --- | --- |
| Ironclad | binary | 24.2% (1447/5990) | 22.6% (63/279) | — (0/0) |
| Ironclad | practice | 8.1% (540/6687) | 11.0% (70/634) | 20.0% (2/10) |
| Ironclad | local | 4.3% (304/7139) | 5.4% (57/1050) | 8.5% (4/47) |
| Ironclad | full | 5.3% (379/7143) | 5.9% (54/923) | 6.2% (2/32) |
| Silent | binary | 23.8% (1263/5311) | 28.8% (19/66) | — (0/0) |
| Silent | practice | 6.5% (372/5695) | 3.8% (8/208) | 0.0% (0/8) |
| Silent | local | 4.9% (312/6427) | 7.1% (30/424) | — (0/0) |
| Silent | full | 6.5% (408/6297) | 5.4% (20/369) | 12.5% (1/8) |

| Card | Arm | Picked | Drawn | Playable | First chance | Used | Trigger | Playable, unused | Reused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MASTER_PLANNER | control | 9 | 9 | 9 | 0 | 2 | 1 | 7 | 0 |
| MASTER_PLANNER | full | 9 | 9 | 9 | 0 | 3 | 1 | 6 | 0 |
| MASTER_PLANNER | local | 13 | 13 | 13 | 0 | 4 | 0 | 9 | 0 |
| CORROSIVE_WAVE | control | 11 | 11 | 11 | 0 | 8 | 0 | 3 | 2 |
| CORROSIVE_WAVE | full | 9 | 9 | 9 | 0 | 7 | 0 | 2 | 2 |
| CORROSIVE_WAVE | local | 12 | 12 | 12 | 0 | 6 | 0 | 6 | 0 |

Card use counts runs after a reward pick. The replay needs a matching instance for reuse. The trigger column counts a narrow class of marking or generation events. These observations cannot establish causal dependence or human enjoyment.

### Knowledge graph

Raw and graph-assisted rankings on fixed menus with different graph scores. The raw change compares the same network family against the 152-batch parent. Runtime reranking alone cannot demonstrate that the network has learned the graph.

| Hero | Arm | Raw | With graph | Top card changes | Raw Δ from parent (pp) |
| --- | --- | --- | --- | --- | --- |
| Ironclad | control | 54.6% | 96.0% | 39/80 | +3.75 [-0.21, +8.12] |
| Ironclad | full | 50.0% | 96.7% | 45/80 | -0.83 [-4.79, +3.33] |
| Ironclad | local | 49.8% | 93.8% | 39/80 | -1.04 [-6.67, +4.58] |
| Silent | control | 55.8% | 94.2% | 38/80 | +1.88 [-2.50, +6.88] |
| Silent | full | 55.2% | 95.0% | 43/80 | +1.25 [-3.75, +6.67] |
| Silent | local | 51.0% | 94.8% | 42/80 | -2.92 [-8.33, +2.71] |

For each tracked card on natural Fork menus, contributions are in percentage points, averaged over both insertion orders of the focal card bias and the remaining card biases.

| Card | Menus | Zero bias | Higher rival | Mass fell | Off | Own Δ | Rivals Δ | On | 4× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 236 | 62 | 62 | 57 | 34.4% | +36.94 | -19.44 | 51.9% | 53.4% |
| Juggling | 239 | 112 | 104 | 101 | 21.6% | +16.86 | -15.01 | 23.4% | 28.3% |
| Stoke | 42 | 31 | 29 | 29 | 25.5% | +12.24 | -20.03 | 17.7% | 15.1% |
| Thrash | 52 | 34 | 28 | 28 | 39.9% | +9.71 | -20.56 | 29.0% | 25.2% |
| Acrobatics | 176 | 76 | 49 | 45 | 32.9% | +26.34 | -16.27 | 43.0% | 43.8% |
| Adrenaline | 30 | 14 | 13 | 12 | 42.4% | +24.16 | -21.51 | 45.1% | 42.4% |
| Corrosive Wave | 21 | 6 | 6 | 5 | 31.3% | +37.69 | -23.60 | 45.4% | 47.1% |
| Envenom | 29 | 5 | 4 | 3 | 20.5% | +42.96 | -19.79 | 43.7% | 51.1% |
| Grand Finale | 31 | 9 | 19 | 18 | 26.3% | +13.83 | -21.90 | 18.3% | 20.4% |
| Master Planner | 36 | 15 | 15 | 14 | 22.4% | +22.18 | -16.72 | 27.9% | 30.8% |
| Prepared | 581 | 298 | 142 | 136 | 43.4% | +22.65 | -14.05 | 52.0% | 50.7% |

## Reproduction

Run from `spirejoy/` in the prepared workspace. Public files contain code and aggregate results. A complete replication needs the local simulator, feature tables, archived self-play, self-trained parent checkpoints and held diagnostic panels. Training expects fresh output directories. The Apple Silicon offline package includes the frozen policies, simulator and instructions in START.md. It leaves the live advisor unchanged.

~~~sh
mkdir -p runs/g113
uv run --locked python g113_bank.py 6 train hold
uv run --locked --with torch python g113_train.py 6
uv run --locked python g113_play.py test 6
uv run --locked python g113_play.py hold 6
uv run --locked --with torch python g113_stages.py 6
uv run --locked --with torch python g113_proof.py
uv run --locked --with torch python g113_audit.py 4
uv run --locked --with torch python g113_transfer.py
uv run --locked --with torch python g113_scale.py
uv run --locked python g113_panel.py
uv run --locked python g113_repeat_pairs.py 5
uv run --locked python g113_receipts.py 6 control local full
uv run --locked python g113_opportunities.py
uv run --locked python g113_repeat.py 4
uv run --locked --with torch python g113_report.py
uv run --locked --with torch python g113_release.py
~~~
