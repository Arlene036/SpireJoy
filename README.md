# SpireJoy · Scratch 114

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. A directed knowledge graph changes how the policy ranks offered cards. A separate rule model evaluates observed battles at run end. Both heroes share weights. The project trains from random initialization without author policy weights, human gameplay decisions or player ratings.

**Research checkpoint.** With 1,000 matched A10 openings per hero, staged training at batch 128 clears Act 1 in 127 Ironclad and 52 Silent runs, versus 66 and 31 for win-only training. Batch 176 Confirm clears Act 1 in 190 and 128 runs and records no full wins for either hero. The only full victory comes from a Focus inference variant on Ironclad. Its rule score is 0.544, below the 0.70 threshold. No arm records a Joy win. Replaying that opening with 64 fresh sampling streams produces no further wins for that variant. These are simulator measurements without human ratings. The live advisor is unchanged. [Turn-by-turn victory log](spirejoy/GRAPH114_WINS.md)

[Technical report](spirejoy/GRAPH114.md) · [Protocol](spirejoy/GRAPH114_PLAN.md) · [A10 results](spirejoy/results/graph114.json) · [Training audit](spirejoy/results/graph114-training.json) · [Draft choices](spirejoy/results/graph114-choices.json) · [Single draft interventions](spirejoy/results/graph114-decisions.json)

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
              Act 1 + Act 2 self-play → shared + combat blocks
              Every fourth offline step, also evaluate raw logits

               [Same hand]   [Action A]   [Action B] ... [End turn]
                                  ↓            ↓             ↓
                           Paired continuations on four streams
                                ╱                      ╲
                     Clear differences           Both always clear
                           ↓                             ↓
                    [Survival pairs]           [Realized Joy pairs]
                                ╲                      ╱
                          Bounded loss on action margins
                                     ↓
                        Shared block + combat tower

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

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g114_train.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL.

The [initialization audit](spirejoy/results/graph103-origin.json) recreates 47 tensors. The [first stage](spirejoy/results/graph114-stages.json) removes the run win flag before computing policy advantages. Search can still assess local fight outcomes. The 128-batch pure win and staged references have the same batch count. The pure win policy had too little signal for a main optimizer step in its first 64 batches. The staged policy took 128 steps in that period. The comparison includes this difference in update frequency.

| Policy | Training batches | Signal or intervention |
| --- | --- | --- |
| win64, binary | 64, 128 | Full victory only |
| joy64, practice | 64, 128 | Joy only for 64 batches, then the mixed return |
| parent | 152 | Joint PPO and combat distillation |
| control | 176 | Fork, two streams per action and a single softplus ranking task |
| local | 176 | Focus, self-play distillation without the pair correction |
| full | 176 | Confirm, four streams per action and two balanced tasks |

### Matched training

All three continuations use the same 152-batch parent, optimizer resets, rollout starts, streams and return. The last 24 batches have 48 online distillation steps and 96 offline steps per batch. Each offline step uses 16 early and 16 late states for each hero. The offline archive includes lost fights. The simulator's selected action is discarded. The 0.30 sampling temperature is removed before distilling the teacher distribution.

For all three policies, a frozen self-trained policy supplies the first 128 Act 2 entries per hero from training openings, in order of arrival by opening index. Search at those entries yields 11,667 Ironclad and 15,695 Silent multi-action combat states in Act 2. The [terminal score](spirejoy/joyrm/earned111.py) averages the best four cleared fight scores per act with zero padding. For all three arms,

$$
K=\frac{1}{12}\sum_{a=1}^3\sum_{i=1}^4 q^{\mathrm{clear}}_{a,(i)}
\qquad R_{153:176}=(W+.90 K+.10 J)/2.
$$

### Paired fight tasks

Select one hand per fight at most, within the first three Act 2 fights, by how much search favors a different top action. Try each legal action in two blocks of two matched streams. A frozen self-trained policy continues without search. For survival, require no reversal and at least one strict fight win advantage in each block. For enjoyment, both actions must clear in all four trials and one must score over $0.02/0.30$ higher in local Joy every time. Otherwise abstain. Use two hands per hero per task every fourth replay update, averaging first within each hand. The bounded loss uses raw logits $z$. It reduces the influence of extreme mistakes but can also make them hard to reverse. Confirm needs 22,036 extra continuations across 765 hands, double the simulator budget of the Fork correction.
$$
d=z_i-z_j,\qquad \ell(d)=1-\frac{d}{\sqrt{4+d^2}}
$$

$$
L_{\text{pairs}}=\tfrac12\mathbb E_{\text{clear}}[\ell(d)]
                 +\tfrac12\mathbb E_{\text{joy}}[\ell(d)],\quad
L_{\text{replay}}(t)=L_{\text{transfer}}+
0.08\,\mathbf 1_{4\mid t}L_{\text{pairs}} .
$$

## Full runs from floor one

Each setting plays the same 1,000 fresh openings per hero. The intervals reflect differences across paired openings, with one training initialization. A joy win requires victory and $J\ge0.70$. A dash denotes an undefined conditional ratio. There is no human satisfaction measurement. Exit size includes deaths.

Binary and practice are the 128-batch references. Control, local and full denote Fork, Focus and Confirm. A `_net` suffix turns off combat search. Off and boost set the Confirm graph multiplier to zero or four. Save_focus and saving set combat temperature to 0.30 and adjust simulated potion cost by room for Focus and Confirm.

| Hero | Contrast | Win-only J | Staged J | Win-only Act 1 | Staged Act 1 | Δ Act 1 | Δ Act 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | joy64 − win64 | 0.1816 | 0.2037 | 66 | 84 | +1.80 [-0.10, +3.90] | +0.10 [+0.00, +0.30] |
| Ironclad | practice − binary | 0.1827 | 0.2254 | 66 | 127 | +6.10 [+3.90, +8.60] | +0.40 [+0.10, +0.80] |
| Silent | joy64 − win64 | 0.2074 | 0.2365 | 23 | 43 | +2.00 [+0.40, +3.60] | +0.00 [+0.00, +0.00] |
| Silent | practice − binary | 0.2094 | 0.2664 | 31 | 52 | +2.10 [+0.40, +3.80] | +0.10 [+0.00, +0.40] |

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 66 | 0 | 0 | 0.0% | 0.0% | — | 0.1827 | 16.6 | 0 |
| binary | Silent | 31 | 0 | 0 | 0.0% | 0.0% | — | 0.2094 | 18.0 | 0 |
| practice | Ironclad | 127 | 4 | 0 | 0.0% | 0.0% | — | 0.2254 | 18.8 | 0 |
| practice | Silent | 52 | 1 | 0 | 0.0% | 0.0% | — | 0.2664 | 19.5 | 0 |
| parent | Ironclad | 175 | 5 | 0 | 0.0% | 0.0% | — | 0.2319 | 19.4 | 0 |
| parent | Silent | 113 | 0 | 0 | 0.0% | 0.0% | — | 0.2817 | 20.4 | 0 |
| control | Ironclad | 176 | 5 | 0 | 0.0% | 0.0% | — | 0.2275 | 19.7 | 0 |
| control | Silent | 107 | 0 | 0 | 0.0% | 0.0% | — | 0.2709 | 20.3 | 0 |
| local | Ironclad | 212 | 5 | 0 | 0.0% | 0.0% | — | 0.2337 | 20.0 | 0 |
| local | Silent | 121 | 0 | 0 | 0.0% | 0.0% | — | 0.2793 | 20.6 | 0 |
| full | Ironclad | 190 | 7 | 0 | 0.0% | 0.0% | — | 0.2340 | 19.9 | 0 |
| full | Silent | 128 | 5 | 0 | 0.0% | 0.0% | — | 0.2790 | 20.6 | 0 |
| control_net | Ironclad | 25 | 0 | 0 | 0.0% | 0.0% | — | 0.1814 | 17.2 | 0 |
| control_net | Silent | 17 | 0 | 0 | 0.0% | 0.0% | — | 0.2208 | 18.5 | 0 |
| local_net | Ironclad | 38 | 0 | 0 | 0.0% | 0.0% | — | 0.1853 | 17.3 | 0 |
| local_net | Silent | 9 | 0 | 0 | 0.0% | 0.0% | — | 0.2270 | 18.6 | 0 |
| full_net | Ironclad | 33 | 0 | 0 | 0.0% | 0.0% | — | 0.1849 | 17.3 | 0 |
| full_net | Silent | 16 | 0 | 0 | 0.0% | 0.0% | — | 0.2261 | 18.6 | 0 |
| off | Ironclad | 181 | 4 | 0 | 0.0% | 0.0% | — | 0.2276 | 19.8 | 0 |
| off | Silent | 108 | 1 | 0 | 0.0% | 0.0% | — | 0.2731 | 20.4 | 0 |
| boost | Ironclad | 194 | 6 | 0 | 0.0% | 0.0% | — | 0.2332 | 19.9 | 0 |
| boost | Silent | 133 | 1 | 0 | 0.0% | 0.0% | — | 0.2793 | 20.6 | 0 |
| save_focus | Ironclad | 253 | 14 | 1 | 0.1% | 0.0% | 0.0% | 0.2383 | 20.5 | 0 |
| save_focus | Silent | 160 | 1 | 0 | 0.0% | 0.0% | — | 0.2808 | 21.1 | 0 |
| saving | Ironclad | 273 | 12 | 0 | 0.0% | 0.0% | — | 0.2431 | 20.5 | 0 |
| saving | Silent | 153 | 2 | 0 | 0.0% | 0.0% | — | 0.2850 | 20.9 | 0 |

| Difference | Hero | Act 1 | Act 2 |
| --- | --- | --- | --- |
| practice-binary | Ironclad | +6.10 [+3.90, +8.60] | +0.40 [+0.10, +0.80] |
| practice-binary | Silent | +2.10 [+0.40, +3.80] | +0.10 [+0.00, +0.40] |
| full-parent | Ironclad | +1.50 [-1.50, +4.40] | +0.20 [-0.40, +0.80] |
| full-parent | Silent | +1.50 [-1.10, +4.00] | +0.50 [+0.10, +1.00] |
| local-control | Ironclad | +3.60 [+0.80, +6.30] | +0.00 [-0.60, +0.60] |
| local-control | Silent | +1.40 [-1.00, +3.70] | +0.00 [+0.00, +0.00] |
| full-local | Ironclad | -2.20 [-4.90, +0.70] | +0.20 [-0.50, +0.90] |
| full-local | Silent | +0.70 [-1.60, +3.00] | +0.50 [+0.10, +1.00] |
| full-control | Ironclad | +1.40 [-1.30, +4.00] | +0.20 [-0.40, +0.80] |
| full-control | Silent | +2.10 [-0.20, +4.40] | +0.50 [+0.10, +1.00] |
| full_net-local_net | Ironclad | -0.50 [-2.00, +1.00] | +0.00 [+0.00, +0.00] |
| full_net-local_net | Silent | +0.70 [-0.20, +1.70] | +0.00 [+0.00, +0.00] |
| full_net-control_net | Ironclad | +0.80 [-0.70, +2.30] | +0.00 [+0.00, +0.00] |
| full_net-control_net | Silent | -0.10 [-1.20, +0.90] | +0.00 [+0.00, +0.00] |
| full-full_net | Ironclad | +15.70 [+13.20, +18.30] | +0.70 [+0.20, +1.20] |
| full-full_net | Silent | +11.20 [+9.00, +13.30] | +0.50 [+0.10, +1.00] |
| full-off | Ironclad | +0.90 [-1.60, +3.30] | +0.30 [-0.20, +0.90] |
| full-off | Silent | +2.00 [-0.20, +4.20] | +0.40 [-0.10, +0.90] |
| boost-full | Ironclad | +0.40 [-1.60, +2.40] | -0.10 [-0.70, +0.50] |
| boost-full | Silent | +0.50 [-1.20, +2.20] | -0.40 [-0.80, -0.10] |
| saving-save_focus | Ironclad | +2.00 [-0.80, +4.80] | -0.20 [-1.10, +0.70] |
| saving-save_focus | Silent | -0.70 [-3.10, +1.80] | +0.10 [-0.20, +0.40] |
| saving-full | Ironclad | +8.30 [+5.30, +11.30] | +0.50 [-0.30, +1.30] |
| saving-full | Silent | +2.50 [+0.00, +5.10] | -0.30 [-0.80, +0.20] |

| Hero | Arm | Boss 1 seen | Act 1 | One fight in Act 2 | Boss 2 seen | Act 2 | Boss 3 seen | Wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 515 | 176 | 176 | 28 | 5 | 1 | 0 |
| Ironclad | local | 536 | 212 | 212 | 35 | 5 | 0 | 0 |
| Ironclad | full | 534 | 190 | 190 | 38 | 7 | 2 | 0 |
| Ironclad | save_focus | 583 | 253 | 253 | 50 | 14 | 4 | 1 |
| Ironclad | saving | 593 | 273 | 273 | 50 | 12 | 3 | 0 |
| Silent | control | 375 | 107 | 107 | 8 | 0 | 0 | 0 |
| Silent | local | 391 | 121 | 120 | 13 | 0 | 0 | 0 |
| Silent | full | 411 | 128 | 128 | 11 | 5 | 0 | 0 |
| Silent | save_focus | 455 | 160 | 160 | 19 | 1 | 0 | 0 |
| Silent | saving | 464 | 153 | 153 | 21 | 2 | 0 | 0 |

## Combat ranking and transfer

The diagnostic panel uses 64 previously studied openings per hero excluded from fitting. Average over pairs per hand, hands per opening and finally openings. Intervals resample openings. Opposed counts cases where search ranks the better measured outcome lower. Top changes compare the unassisted choices of Focus and Confirm.

| Split | Hero | Hands | Rankable | Eligible openings | Opposed | Search accuracy | Fork | Focus | Confirm | Confirm − Focus (pp) | Top changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | Ironclad | 383 | 167 | 105 | 269/1099 | 72.3% | 70.1% | 70.1% | 71.2% | +1.17 [-1.41, +4.11] | 52 |
| train | Silent | 382 | 160 | 102 | 216/1113 | 78.0% | 75.3% | 76.2% | 77.2% | +1.02 [+0.13, +2.01] | 73 |
| hold | Ironclad | 192 | 85 | 50 | 115/501 | 74.0% | 71.2% | 73.9% | 73.9% | +0.01 [-0.46, +0.67] | 18 |
| hold | Silent | 189 | 75 | 50 | 103/450 | 72.2% | 70.6% | 73.2% | 73.2% | +0.05 [-1.59, +1.82] | 17 |

| Set | Hero | Source | Pairs | Openings | Search | Fork | Focus | Confirm | Confirm − Focus (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | Ironclad | joy | 423 | 74 | 63.9% | 67.7% | 65.0% | 64.6% | -0.42 [-4.99, +3.96] |
| train | Ironclad | clear | 676 | 63 | 81.6% | 75.2% | 77.4% | 78.7% | +1.35 [-0.49, +4.04] |
| train | Ironclad | opposed | 269 | 67 | 0.0% | 27.1% | 26.7% | 23.5% | -3.22 [-8.31, +0.86] |
| train | Silent | joy | 400 | 74 | 69.1% | 68.5% | 70.0% | 71.5% | +1.47 [+0.02, +3.40] |
| train | Silent | clear | 713 | 67 | 87.6% | 83.6% | 84.1% | 85.0% | +0.94 [-0.14, +2.15] |
| train | Silent | opposed | 216 | 60 | 0.0% | 28.7% | 26.0% | 28.4% | +2.34 [-0.67, +6.61] |
| hold | Ironclad | joy | 257 | 40 | 73.8% | 67.7% | 69.5% | 69.7% | +0.16 [-0.47, +0.94] |
| hold | Ironclad | clear | 244 | 25 | 77.3% | 74.7% | 80.0% | 79.3% | -0.71 [-1.82, +0.00] |
| hold | Ironclad | opposed | 115 | 30 | 0.0% | 27.5% | 29.4% | 29.4% | +0.00 [+0.00, +0.00] |
| hold | Silent | joy | 210 | 29 | 63.7% | 64.0% | 65.6% | 66.4% | +0.87 [-1.61, +3.90] |
| hold | Silent | clear | 240 | 28 | 82.6% | 78.2% | 81.4% | 80.6% | -0.77 [-2.36, +0.79] |
| hold | Silent | opposed | 103 | 33 | 0.0% | 19.7% | 20.2% | 20.7% | +0.43 [-4.62, +5.48] |

The paired continuation uses a common frozen actor. Expected measures use softmax probabilities at unit temperature and the mean of four measurements per action. Value is local clear times (0.70 + 0.30 × fight Joy). The log loss and temperature grid use common softplus scoring. Only training pairs determine the rescaling temperature. This rescaling cannot change the top decision.

| Hero | Metric | Openings | Search | Fork | Focus | Confirm | Confirm − Focus |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | loss | 50 | 1.6497 | 0.8329 | 1.0648 | 1.1250 | +0.0602 [+0.0161, +0.1139] |
| Ironclad | top_clear | 64 | 0.8971 | 0.8906 | 0.8932 | 0.8919 | -0.0013 [-0.0078, +0.0065] |
| Ironclad | expected_clear | 64 | 0.8970 | 0.8899 | 0.8914 | 0.8915 | +0.0002 [-0.0006, +0.0009] |
| Ironclad | expected_value | 64 | 0.7270 | 0.7203 | 0.7215 | 0.7217 | +0.0002 [-0.0005, +0.0009] |
| Silent | loss | 50 | 1.9252 | 0.8036 | 1.0400 | 1.1242 | +0.0842 [+0.0380, +0.1370] |
| Silent | top_clear | 64 | 0.7975 | 0.7956 | 0.7930 | 0.7904 | -0.0026 [-0.0065, +0.0000] |
| Silent | expected_clear | 64 | 0.7985 | 0.7884 | 0.7889 | 0.7888 | -0.0001 [-0.0010, +0.0010] |
| Silent | expected_value | 64 | 0.6605 | 0.6519 | 0.6524 | 0.6524 | +0.0000 [-0.0008, +0.0009] |

| Hero | Actor | Temperature | Mean absolute margin | Log loss | Rescaled |
| --- | --- | --- | --- | --- | --- |
| Ironclad | control | 3.0 | 2.6188 | 0.8329 | 0.6013 |
| Ironclad | local | 4.0 | 3.6917 | 1.0648 | 0.6033 |
| Ironclad | full | 4.0 | 3.9808 | 1.1250 | 0.6047 |
| Silent | control | 2.5 | 2.7112 | 0.8036 | 0.5910 |
| Silent | local | 4.0 | 4.0873 | 1.0400 | 0.5754 |
| Silent | full | 4.0 | 4.4435 | 1.1242 | 0.5808 |

Each Act 2 reset continues four times. These restarts are excluded from the full-run results.

| Hero | Arm | Rollouts | First | Three | Reached boss | Act 2 clear | Finished suffix | Fight mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control_net | 256 | 255 | 110 | 12 | 2 | 0 | 0.339 |
| Ironclad | local_net | 256 | 256 | 112 | 8 | 1 | 0 | 0.352 |
| Ironclad | full_net | 256 | 256 | 110 | 16 | 3 | 0 | 0.348 |
| Ironclad | control | 256 | 256 | 218 | 57 | 13 | 0 | 0.407 |
| Ironclad | local | 256 | 256 | 226 | 50 | 12 | 0 | 0.415 |
| Ironclad | full | 256 | 256 | 220 | 65 | 12 | 0 | 0.404 |
| Ironclad | save_focus | 256 | 256 | 217 | 71 | 11 | 0 | 0.406 |
| Ironclad | saving | 256 | 256 | 211 | 61 | 15 | 0 | 0.402 |
| Silent | control_net | 256 | 244 | 63 | 1 | 0 | 0 | 0.390 |
| Silent | local_net | 256 | 241 | 78 | 3 | 0 | 0 | 0.405 |
| Silent | full_net | 256 | 246 | 73 | 3 | 0 | 0 | 0.398 |
| Silent | control | 256 | 255 | 180 | 25 | 5 | 0 | 0.444 |
| Silent | local | 256 | 255 | 179 | 24 | 7 | 0 | 0.445 |
| Silent | full | 256 | 256 | 174 | 30 | 5 | 0 | 0.449 |
| Silent | save_focus | 256 | 255 | 172 | 32 | 6 | 0 | 0.443 |
| Silent | saving | 256 | 256 | 177 | 31 | 2 | 0 | 0.444 |

| Hero | Contrast | Δ first three | Δ Act 2 |
| --- | --- | --- | --- |
| Ironclad | full_net-local_net | -0.78 [-7.42, +6.25] | +0.78 [+0.00, +1.95] |
| Ironclad | full-local | -2.34 [-5.86, +1.17] | +0.00 [-2.34, +2.34] |
| Ironclad | full-full_net | +42.97 [+35.16, +50.39] | +3.52 [+1.56, +6.25] |
| Ironclad | saving-save_focus | -2.34 [-5.08, +0.39] | +1.56 [-0.78, +4.30] |
| Silent | full_net-local_net | -1.95 [-7.03, +3.12] | +0.00 [+0.00, +0.00] |
| Silent | full-local | -1.95 [-6.64, +3.12] | -0.78 [-3.91, +1.95] |
| Silent | full-full_net | +39.45 [+31.25, +48.05] | +1.95 [+0.39, +4.30] |
| Silent | saving-save_focus | +1.95 [-1.56, +5.47] | -1.56 [-3.52, +0.00] |

## Offer-conditioned choices

The [community reference](spirejoy/V8_FORK_RESULTS.md) aggregates 30,624 Ironclad and 25,772 Silent games on v0.111.0. Model fractions are picks per offer. Different routes and survival change which offers appear. Community data only enter the report.

| Card | Community | binary | practice | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 33.3% (58/174) | 53.8% (112/208) | 48.7% (110/226) | 52.2% (118/226) | 52.5% (128/244) | 32.0% (73/228) | 54.9% (129/235) |
| Juggling | 11.1% | 28.3% (51/180) | 15.1% (29/192) | 21.5% (44/205) | 23.7% (50/211) | 27.3% (59/216) | 18.6% (43/231) | 32.9% (74/225) |
| Stoke | 49.7% | 22.2% (6/27) | 22.2% (8/36) | 25.0% (9/36) | 30.2% (16/53) | 24.4% (11/45) | 36.6% (15/41) | 19.5% (8/41) |
| Thrash | 39.7% | 18.2% (2/11) | 17.6% (6/34) | 24.1% (7/29) | 23.9% (11/46) | 11.1% (5/45) | 28.6% (10/35) | 10.6% (5/47) |
| Ironclad skip | — | 22.9% (1390/6079) | 7.9% (570/7219) | 5.1% (396/7712) | 4.1% (331/8037) | 5.1% (403/7931) | 4.9% (387/7867) | 5.0% (400/7947) |
| Acrobatics | 45.0% | 37.1% (65/175) | 48.4% (90/186) | 45.0% (94/209) | 46.9% (105/224) | 43.9% (93/212) | 33.6% (76/226) | 50.7% (104/205) |
| Adrenaline | 76.0% | 0.0% (0/8) | 43.8% (7/16) | 41.9% (13/31) | 40.7% (11/27) | 30.8% (8/26) | 25.0% (6/24) | 42.3% (11/26) |
| Corrosive Wave | 13.0% | 13.6% (3/22) | 41.7% (10/24) | 62.5% (15/24) | 58.8% (20/34) | 61.8% (21/34) | 33.3% (11/33) | 58.1% (18/31) |
| Envenom | 28.1% | 55.0% (11/20) | 38.1% (8/21) | 50.0% (12/24) | 51.5% (17/33) | 36.7% (11/30) | 22.7% (5/22) | 40.0% (10/25) |
| Grand Finale | 3.7% | 23.1% (3/13) | 25.0% (5/20) | 23.3% (7/30) | 26.5% (9/34) | 14.6% (6/41) | 36.4% (12/33) | 26.5% (9/34) |
| Master Planner | 15.2% | 27.3% (6/22) | 10.5% (2/19) | 33.3% (11/33) | 21.6% (8/37) | 26.8% (11/41) | 20.9% (9/43) | 30.3% (10/33) |
| Prepared | 37.7% | 36.3% (170/468) | 55.4% (287/518) | 50.8% (302/595) | 52.9% (313/592) | 54.2% (313/577) | 44.2% (252/570) | 54.3% (320/589) |
| Silent skip | — | 23.5% (1298/5533) | 6.5% (395/6032) | 5.7% (382/6717) | 4.7% (327/6962) | 5.3% (365/6915) | 5.3% (354/6735) | 5.2% (360/6969) |

| Hero | Arm | Skip, Act 1 | Act 2 | Act 3 |
| --- | --- | --- | --- | --- |
| Ironclad | binary | 22.8% (1322/5806) | 24.9% (68/273) | — (0/0) |
| Ironclad | practice | 7.6% (499/6594) | 11.3% (68/604) | 14.3% (3/21) |
| Ironclad | local | 3.9% (277/7017) | 5.2% (52/1003) | 11.8% (2/17) |
| Ironclad | full | 4.8% (338/6981) | 7.1% (65/917) | 0.0% (0/33) |
| Silent | binary | 23.5% (1275/5418) | 20.0% (23/115) | — (0/0) |
| Silent | practice | 6.3% (368/5801) | 11.4% (26/228) | 33.3% (1/3) |
| Silent | local | 4.7% (301/6428) | 4.9% (26/534) | — (0/0) |
| Silent | full | 5.1% (326/6387) | 7.5% (38/509) | 5.3% (1/19) |

| Card | Arm | Picked | Drawn | Playable | First chance | Used | Trigger | Playable, unused | Reused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MASTER_PLANNER | control | 11 | 11 | 11 | 0 | 5 | 0 | 6 | 0 |
| MASTER_PLANNER | full | 11 | 11 | 11 | 1 | 4 | 1 | 7 | 0 |
| MASTER_PLANNER | local | 8 | 8 | 8 | 1 | 3 | 0 | 5 | 0 |
| CORROSIVE_WAVE | control | 15 | 15 | 15 | 0 | 10 | 0 | 5 | 2 |
| CORROSIVE_WAVE | full | 21 | 21 | 21 | 1 | 12 | 0 | 9 | 2 |
| CORROSIVE_WAVE | local | 20 | 20 | 20 | 0 | 16 | 0 | 4 | 5 |

Card use counts runs after a reward pick. Reuse requires the same instance. Trigger covers a narrow class of marking or generation events. The following turn audit tracks an extra redraw and reuse after an exhaust for Ironclad, and a discard followed by a matching auto-play for Silent. Subsequent hits need only temporal order. Linked hits require the play to cause tracked direct damage or supply a recorded upstream resource in the same turn. The counts exclude many delayed or ambiguous effects.

| Hero | Arm | Start turns | Subsequent hit | Matched play | Linked hit | Runs with linked hit |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 13439 | 4933 | 75 | 46 | 38 |
| Ironclad | local | 13661 | 4962 | 50 | 40 | 35 |
| Ironclad | full | 13666 | 5055 | 71 | 49 | 43 |
| Silent | control | 12603 | 8566 | 1882 | 1057 | 351 |
| Silent | local | 12530 | 8679 | 2111 | 1294 | 387 |
| Silent | full | 12472 | 8588 | 1987 | 1187 | 383 |

### Knowledge graph

Raw and graph-assisted rankings on fixed menus with different graph scores. The raw change compares against the 152-batch parent. Runtime reranking alone cannot demonstrate that the network has learned the graph.

| Hero | Arm | Raw | With graph | Top card changes | Raw Δ from parent (pp) |
| --- | --- | --- | --- | --- | --- |
| Ironclad | control | 50.0% | 96.7% | 45/80 | -0.83 [-4.79, +3.33] |
| Ironclad | full | 46.2% | 94.4% | 44/80 | -4.58 [-8.75, -0.62] |
| Ironclad | local | 49.8% | 93.8% | 39/80 | -1.04 [-6.67, +4.58] |
| Silent | control | 55.2% | 95.0% | 43/80 | +1.25 [-3.75, +6.67] |
| Silent | full | 52.1% | 94.0% | 41/80 | -1.88 [-7.92, +4.58] |
| Silent | local | 51.0% | 94.8% | 42/80 | -2.92 [-8.33, +2.71] |

For 96 new openings per hero, select the first draft where switching on the graph moves at least 0.10 of the action probability mass. Try every option including skip on two extra streams and use a common continuation after this decision. Contrast the probability-weighted results at different graph strengths. Differences and intervals are multiplied by 100. This panel is conditional on exposure.

| Hero | Contrast | Menus | Branches | Top changes | TV | Next three | Mean J | Train return |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | boost-full | 91 | 728 | — | — | +0.21 [-0.58, +1.06] | -0.05 [-0.36, +0.22] | -0.01 [-0.18, +0.14] |
| Ironclad | full-off | 91 | 728 | 58 | 46.9% | -0.11 [-2.44, +2.16] | +0.06 [-0.57, +0.68] | +0.20 [-0.18, +0.55] |
| Silent | boost-full | 90 | 720 | — | — | +0.58 [-0.08, +1.31] | +0.01 [-0.10, +0.10] | +0.02 [-0.04, +0.08] |
| Silent | full-off | 90 | 720 | 51 | 46.9% | -2.15 [-5.55, +1.28] | +0.43 [-0.05, +0.89] | +0.04 [-0.18, +0.27] |

The graph changes 109 of 181 top choices on high-impact menus. The return intervals include zero for both heroes, including the fourfold multiplier. This inference intervention cannot establish what the network learned from graph exposure during training.

### Rechecking changed combat decisions

In a [post hoc check](spirejoy/results/graph114-recheck.json), the two raw networks disagree on 35 of 381 hands. Replay all legal actions on 16 additional streams per hand, 4,112 continuations in total. Both arms use the same frozen continuation. Joint counts are raw trials. Average the paired differences within each hand and then within each opening. Resample openings. Multiply differences and intervals by 100. Only trials in which both actions clear the fight enter the Joy comparison.

| Hero | Switches | Starts | Both lose | Confirm only | Focus only | Both clear | Δ clear | Δ Joy given both clear |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 18 | 15 | 17 | 9 | 10 | 252 | -0.42 [-2.50, +2.08] | +0.78 [-0.42, +2.29] |
| Silent | 17 | 16 | 47 | 13 | 10 | 202 | +1.17 [-3.52, +6.64] | -0.61 [-3.68, +2.95] |

On natural Confirm menus, contributions are in percentage points averaged over both insertion orders of the focal card bias and the remaining card biases.

| Card | Menus | Zero bias | Higher rival | Mass fell | Off | Own Δ | Rivals Δ | On | 4× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 244 | 78 | 54 | 50 | 33.5% | +36.21 | -16.30 | 53.4% | 55.7% |
| Juggling | 216 | 108 | 72 | 70 | 19.2% | +19.82 | -11.05 | 27.9% | 33.8% |
| Stoke | 45 | 27 | 29 | 29 | 28.4% | +13.51 | -17.60 | 24.3% | 24.0% |
| Thrash | 45 | 32 | 34 | 33 | 39.9% | +7.21 | -29.55 | 17.5% | 14.7% |
| Acrobatics | 212 | 89 | 47 | 45 | 31.8% | +28.12 | -14.60 | 45.3% | 48.3% |
| Adrenaline | 26 | 11 | 14 | 13 | 51.8% | +21.62 | -33.99 | 39.5% | 34.7% |
| Corrosive Wave | 34 | 15 | 8 | 6 | 32.0% | +32.24 | -13.28 | 51.0% | 51.0% |
| Envenom | 30 | 4 | 6 | 5 | 20.3% | +46.56 | -18.01 | 48.8% | 56.3% |
| Grand Finale | 41 | 22 | 26 | 25 | 30.8% | +7.91 | -20.32 | 18.4% | 17.3% |
| Master Planner | 41 | 18 | 17 | 16 | 19.8% | +23.29 | -13.75 | 29.4% | 32.2% |
| Prepared | 577 | 301 | 123 | 115 | 45.9% | +21.80 | -12.32 | 55.3% | 54.7% |

## Reproduction

Run from `spirejoy/` in the prepared workspace. Public files contain code and aggregate results. A complete replication needs the local simulator, feature tables, archived self-play, self-trained parent checkpoints and held diagnostic panels. Training expects fresh output directories. The Apple Silicon offline package includes the frozen policies, simulator and instructions in START.md. It leaves the live advisor unchanged.

~~~sh
mkdir -p runs/g114
uv run --locked python g113_bank.py 6 train hold
uv run --locked python g113_repeat_pairs.py 6
uv run --locked python g114_bank.py 6
uv run --locked --with torch python g114_train.py 6
uv run --locked python g114_play.py test 6
uv run --locked python g114_play.py hold 6
uv run --locked --with torch python g114_stages.py 6
uv run --locked --with torch python g114_proof.py
uv run --locked --with torch python g114_audit.py 4
uv run --locked --with torch python g114_transfer.py
uv run --locked --with torch python g114_recheck.py 5
uv run --locked python g114_panel.py
uv run --locked python g114_decisions.py 5
uv run --locked python g114_receipts.py 6 control local full
uv run --locked python g114_opportunities.py
uv run --locked python g114_repeat.py 4
uv run --locked --with torch python g114_report.py
uv run --locked python g114_winlog.py
uv run --locked --with torch python g114_release.py
~~~
