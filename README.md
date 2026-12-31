# SpireJoy · Scratch 112

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. A directed knowledge graph changes how the policy ranks offered cards. A separate rule model evaluates observed battles at run end. Both heroes share weights. The project trains from random initialization without author policy weights, human gameplay decisions or player ratings.

**Result.** The staged policy cleared Act 1 in 125 of 1,000 Ironclad runs and 47 of 1,000 Silent runs. Matched win-only controls cleared 55 and 37. Both new continuations finished with zero full A10 victories in 1,000 runs per hero. Joy wins per victory remain undefined. Focus is a research candidate. The live advisor is unchanged.

Focus acquired Master Planner on 17 of 42 offers. The card was drawn and playable in all 17 runs, but used in four. Only two decks had two or more cards from the graph’s first discard support group at acquisition. Focus played Corrosive Wave in 12 of 15 acquisition runs and reused the same instance within a fight in two. These checks are [post-hoc observations](spirejoy/results/graph112-opportunities.json). Training assigns no card-specific rewards.

[Detailed report](spirejoy/GRAPH112.md) · [Protocol](spirejoy/GRAPH112_PLAN.md) · [A10 results](spirejoy/results/graph112.json) · [Training checks](spirejoy/results/graph112-training.json) · [Choices](spirejoy/results/graph112-choices.json) · [Combat branches](spirejoy/results/graph112-switch.json)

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
              Split   [Act 1] [new Act 2]  → combat block and head only
              Blend, Focus and Split reset two of eight starts per hero
              Earlier resets as training progresses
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

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g112_train.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL.

The [initialization audit](spirejoy/results/graph103-origin.json) recreates 47 tensors. The [first stage](spirejoy/results/graph112-stages.json) removes the run win flag before computing policy advantages. Search can still assess local fight outcomes. The 128-batch pure win and staged references have the same batch count. The pure win policy had too little signal for a main optimizer step in its first 64 batches. The staged policy took 128 steps in that period. The comparison includes this difference in update frequency.

| Policy | Training batches | Signal or intervention |
| --- | --- | --- |
| win64, binary | 64, 128 | Full victory only |
| joy64, practice | 64, 128 | Joy only for 64 batches, then the mixed return |
| parent | 152 | Joint PPO and combat distillation |
| control | 176 | Blend, archive of early and late self-play |
| local | 176 | Focus, replace late archive with new Act 2 search distributions |
| full | 176 | Split, protect shared parameters during offline replay |

### Matched training

All three continuations use the same 152-batch parent, optimizer resets, rollout starts, streams and return. The last 24 batches have 48 online distillation steps and 96 offline steps per batch. Each offline step uses 16 early and 16 late states for each hero. The offline archive includes lost fights. The simulator's selected action is discarded. The 0.30 sampling temperature is removed before distilling the teacher distribution. For Split, only the combat-specific parameters change during archival updates. Shared parameters still receive online gradients.

For Focus and Split, a frozen Blend policy supplies the first 128 Act 2 entries per hero from training openings, in order of arrival by opening index. Search at those entries yields 11,667 Ironclad and 15,695 Silent multi-action combat states in Act 2. These two arms incur additional simulation cost. Focus changes both the data distribution and teacher settings. The [terminal score](spirejoy/joyrm/earned111.py) averages the best four cleared fight scores per act with zero padding. For all three arms,

$$
K=\frac{1}{12}\sum_{a=1}^3\sum_{i=1}^4 q^{\mathrm{clear}}_{a,(i)}
\qquad R_{153:176}=(W+.90 K+.10 J)/2.
$$

## Full runs from floor one

Each setting plays the same 1,000 fresh openings per hero. The intervals reflect differences across paired openings, with one training initialization. A joy win requires victory and $J\ge0.70$. A dash denotes an undefined conditional ratio. There is no human satisfaction measurement. Exit size includes deaths.

There are 18 configurations including two early checkpoints. Each has 1,000 runs per hero. All share the same openings. The suffix _net disables combat search. Build and combat each replace one Blend tower with its Split counterpart. Off and boost change only Split’s graph multiplier to zero or four. The variants save_old, save_focus and saving set combat temperature to 0.30 and change the potion cost in search for Blend, Focus and Split respectively.

| Hero | Contrast | Win-only J | Staged J | Win-only Act 1 | Staged Act 1 | Δ Act 1 | Δ Act 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | joy64 − win64 | 0.1801 | 0.2017 | 60 | 75 | +1.50 [-0.50, +3.60] | +0.00 [-0.30, +0.30] |
| Ironclad | practice − binary | 0.1799 | 0.2192 | 55 | 125 | +7.00 [+4.70, +9.30] | +0.40 [+0.00, +0.90] |
| Silent | joy64 − win64 | 0.2062 | 0.2357 | 37 | 43 | +0.60 [-1.10, +2.30] | +0.00 [+0.00, +0.00] |
| Silent | practice − binary | 0.2069 | 0.2692 | 37 | 47 | +1.00 [-0.70, +2.70] | -0.10 [-0.30, +0.00] |

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 55 | 1 | 0 | 0.0% | 0.0% | — | 0.1799 | 16.5 | 0 |
| binary | Silent | 37 | 1 | 0 | 0.0% | 0.0% | — | 0.2069 | 18.1 | 0 |
| practice | Ironclad | 125 | 5 | 0 | 0.0% | 0.0% | — | 0.2192 | 18.6 | 0 |
| practice | Silent | 47 | 0 | 0 | 0.0% | 0.0% | — | 0.2692 | 19.6 | 0 |
| parent | Ironclad | 182 | 1 | 0 | 0.0% | 0.0% | — | 0.2327 | 19.2 | 0 |
| parent | Silent | 93 | 2 | 0 | 0.0% | 0.0% | — | 0.2747 | 20.3 | 0 |
| control | Ironclad | 168 | 5 | 0 | 0.0% | 0.0% | — | 0.2231 | 19.6 | 0 |
| control | Silent | 93 | 2 | 0 | 0.0% | 0.0% | — | 0.2689 | 20.3 | 0 |
| local | Ironclad | 195 | 6 | 0 | 0.0% | 0.0% | — | 0.2298 | 19.8 | 0 |
| local | Silent | 113 | 2 | 0 | 0.0% | 0.0% | — | 0.2711 | 20.6 | 0 |
| full | Ironclad | 179 | 5 | 0 | 0.0% | 0.0% | — | 0.2194 | 19.2 | 0 |
| full | Silent | 85 | 0 | 0 | 0.0% | 0.0% | — | 0.2565 | 19.9 | 0 |
| control_net | Ironclad | 25 | 0 | 0 | 0.0% | 0.0% | — | 0.1789 | 17.1 | 0 |
| control_net | Silent | 8 | 0 | 0 | 0.0% | 0.0% | — | 0.2174 | 18.4 | 0 |
| local_net | Ironclad | 24 | 0 | 0 | 0.0% | 0.0% | — | 0.1815 | 17.2 | 0 |
| local_net | Silent | 13 | 0 | 0 | 0.0% | 0.0% | — | 0.2245 | 18.6 | 0 |
| full_net | Ironclad | 15 | 1 | 0 | 0.0% | 0.0% | — | 0.1732 | 16.6 | 0 |
| full_net | Silent | 10 | 0 | 0 | 0.0% | 0.0% | — | 0.2103 | 18.2 | 0 |
| off | Ironclad | 137 | 8 | 0 | 0.0% | 0.0% | — | 0.2167 | 19.1 | 0 |
| off | Silent | 88 | 2 | 0 | 0.0% | 0.0% | — | 0.2547 | 19.9 | 0 |
| boost | Ironclad | 176 | 12 | 0 | 0.0% | 0.0% | — | 0.2184 | 19.2 | 0 |
| boost | Silent | 100 | 0 | 0 | 0.0% | 0.0% | — | 0.2551 | 20.0 | 0 |
| build | Ironclad | 181 | 4 | 0 | 0.0% | 0.0% | — | 0.2195 | 19.2 | 0 |
| build | Silent | 107 | 1 | 0 | 0.0% | 0.0% | — | 0.2610 | 20.1 | 0 |
| combat | Ironclad | 201 | 6 | 0 | 0.0% | 0.0% | — | 0.2276 | 19.7 | 0 |
| combat | Silent | 100 | 2 | 0 | 0.0% | 0.0% | — | 0.2661 | 20.3 | 0 |
| save_old | Ironclad | 230 | 5 | 0 | 0.0% | 0.0% | — | 0.2331 | 20.1 | 0 |
| save_old | Silent | 153 | 2 | 0 | 0.0% | 0.0% | — | 0.2733 | 20.8 | 0 |
| save_focus | Ironclad | 243 | 12 | 0 | 0.0% | 0.0% | — | 0.2367 | 20.4 | 0 |
| save_focus | Silent | 142 | 1 | 0 | 0.0% | 0.0% | — | 0.2777 | 21.1 | 0 |
| saving | Ironclad | 212 | 6 | 0 | 0.0% | 0.0% | — | 0.2273 | 19.6 | 0 |
| saving | Silent | 128 | 1 | 0 | 0.0% | 0.0% | — | 0.2632 | 20.3 | 0 |

Differences are in percentage points with paired 95% bootstrap intervals. Only comparisons at equal budgets isolate changes in the training setup. The saving variants combine two inference changes.

| Difference | Hero | Act 1 | Act 2 |
| --- | --- | --- | --- |
| practice-binary | Ironclad | +7.00 [+4.70, +9.30] | +0.40 [+0.00, +0.90] |
| practice-binary | Silent | +1.00 [-0.70, +2.70] | -0.10 [-0.30, +0.00] |
| full-parent | Ironclad | -0.30 [-3.20, +2.60] | +0.40 [+0.00, +0.90] |
| full-parent | Silent | -0.80 [-3.10, +1.60] | -0.20 [-0.50, +0.00] |
| local-control | Ironclad | +2.70 [-0.10, +5.30] | +0.10 [-0.50, +0.70] |
| local-control | Silent | +2.00 [-0.30, +4.40] | +0.00 [-0.40, +0.40] |
| full-local | Ironclad | -1.60 [-4.40, +1.30] | -0.10 [-0.80, +0.50] |
| full-local | Silent | -2.80 [-5.20, -0.50] | -0.20 [-0.50, +0.00] |
| full-control | Ironclad | +1.10 [-1.70, +4.00] | +0.00 [-0.60, +0.60] |
| full-control | Silent | -0.80 [-3.10, +1.60] | -0.20 [-0.50, +0.00] |
| full-off | Ironclad | +4.20 [+1.80, +6.60] | -0.30 [-0.90, +0.30] |
| full-off | Silent | -0.30 [-2.10, +1.50] | -0.20 [-0.50, +0.00] |
| boost-full | Ironclad | -0.30 [-2.20, +1.50] | +0.70 [+0.10, +1.40] |
| boost-full | Silent | +1.50 [+0.30, +2.80] | +0.00 [+0.00, +0.00] |
| full-full_net | Ironclad | +16.40 [+14.00, +18.80] | +0.40 [-0.00, +0.90] |
| full-full_net | Silent | +7.50 [+5.70, +9.40] | +0.00 [+0.00, +0.00] |
| full_net-local_net | Ironclad | -0.90 [-2.10, +0.20] | +0.10 [+0.00, +0.30] |
| full_net-local_net | Silent | -0.30 [-1.20, +0.70] | +0.00 [+0.00, +0.00] |
| saving-full | Ironclad | +3.30 [+0.50, +6.20] | +0.10 [-0.60, +0.80] |
| saving-full | Silent | +4.30 [+1.90, +6.70] | +0.10 [+0.00, +0.30] |
| saving-save_focus | Ironclad | -3.10 [-6.10, +0.00] | -0.60 [-1.40, +0.20] |
| saving-save_focus | Silent | -1.40 [-4.00, +1.20] | +0.00 [-0.30, +0.30] |
| combat-control | Ironclad | +3.30 [+0.70, +5.90] | +0.10 [-0.50, +0.70] |
| combat-control | Silent | +0.70 [-1.50, +3.00] | +0.00 [-0.40, +0.40] |
| build-control | Ironclad | +1.30 [-1.10, +3.70] | -0.10 [-0.60, +0.40] |
| build-control | Silent | +1.40 [-0.50, +3.30] | -0.10 [-0.50, +0.20] |

## Does the network learn the search correction?

The frozen Blend policy supplies 64 held Act 2 entries per hero. All arms resume the same action prefixes on four new streams. Intervals resample whole openings. These rollouts measure play from the same decks. They are excluded from the floor-one results.

| Hero | Arm | Rollouts | First | Three | Reached boss | Act 2 clear | Finished suffix | Fight mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control_net | 256 | 256 | 107 | 14 | 2 | 0 | 0.344 |
| Ironclad | local_net | 256 | 256 | 112 | 8 | 1 | 0 | 0.352 |
| Ironclad | full_net | 256 | 256 | 102 | 10 | 1 | 0 | 0.354 |
| Ironclad | control | 256 | 256 | 223 | 48 | 17 | 0 | 0.402 |
| Ironclad | local | 256 | 256 | 226 | 50 | 12 | 0 | 0.415 |
| Ironclad | full | 256 | 256 | 215 | 68 | 11 | 0 | 0.406 |
| Ironclad | build | 256 | 256 | 227 | 48 | 13 | 0 | 0.404 |
| Ironclad | combat | 256 | 256 | 218 | 62 | 13 | 0 | 0.403 |
| Ironclad | save_old | 256 | 256 | 220 | 61 | 13 | 0 | 0.408 |
| Ironclad | saving | 256 | 256 | 223 | 62 | 19 | 0 | 0.402 |
| Silent | control_net | 256 | 245 | 66 | 2 | 1 | 0 | 0.392 |
| Silent | local_net | 256 | 241 | 78 | 3 | 0 | 0 | 0.405 |
| Silent | full_net | 256 | 245 | 68 | 0 | 0 | 0 | 0.391 |
| Silent | control | 256 | 256 | 173 | 20 | 7 | 0 | 0.440 |
| Silent | local | 256 | 255 | 179 | 24 | 7 | 0 | 0.445 |
| Silent | full | 256 | 256 | 183 | 35 | 7 | 0 | 0.450 |
| Silent | build | 256 | 256 | 171 | 23 | 6 | 0 | 0.443 |
| Silent | combat | 256 | 256 | 184 | 29 | 4 | 0 | 0.446 |
| Silent | save_old | 256 | 255 | 170 | 26 | 5 | 0 | 0.443 |
| Silent | saving | 256 | 256 | 174 | 31 | 9 | 0 | 0.447 |

| Hero | Contrast | Δ first three | Δ Act 2 |
| --- | --- | --- | --- |
| Ironclad | local_net-control_net | +1.95 [-4.69, +8.59] | -0.39 [-1.17, +0.00] |
| Ironclad | full_net-local_net | -3.91 [-10.94, +3.52] | +0.00 [+0.00, +0.00] |
| Ironclad | full_net-control_net | -1.95 [-9.38, +5.47] | -0.39 [-1.17, +0.00] |
| Ironclad | local-control | +1.17 [-2.73, +5.08] | -1.95 [-6.25, +1.56] |
| Ironclad | full-local | -4.30 [-8.20, -0.78] | -0.39 [-1.95, +1.17] |
| Ironclad | full-control | -3.12 [-7.42, +0.78] | -2.34 [-5.86, +0.78] |
| Ironclad | combat-control | -1.95 [-5.86, +1.56] | -1.56 [-5.47, +1.95] |
| Ironclad | build-control | +1.56 [+0.39, +3.12] | -1.56 [-3.52, +0.00] |
| Ironclad | interaction | -2.73 [-5.08, -0.39] | +0.78 [-1.95, +3.52] |
| Ironclad | full-full_net | +44.14 [+35.16, +52.73] | +3.91 [+1.17, +7.81] |
| Ironclad | saving-save_old | +1.17 [-2.34, +4.69] | +2.34 [-0.39, +5.47] |
| Silent | local_net-control_net | +4.69 [-0.78, +10.16] | -0.39 [-1.17, +0.00] |
| Silent | full_net-local_net | -3.91 [-9.77, +1.56] | +0.00 [+0.00, +0.00] |
| Silent | full_net-control_net | +0.78 [-5.08, +5.86] | -0.39 [-1.17, +0.00] |
| Silent | local-control | +2.34 [-1.17, +6.25] | +0.00 [-1.56, +1.56] |
| Silent | full-local | +1.56 [-3.91, +6.64] | +0.00 [-1.56, +1.56] |
| Silent | full-control | +3.91 [-0.39, +8.20] | +0.00 [-1.95, +1.95] |
| Silent | combat-control | +4.30 [+0.00, +8.59] | -1.17 [-3.52, +0.39] |
| Silent | build-control | -0.78 [-2.34, +0.78] | -0.39 [-2.73, +1.56] |
| Silent | interaction | +0.39 [-2.34, +3.12] | +1.56 [-1.17, +5.08] |
| Silent | full-full_net | +44.92 [+36.33, +53.52] | +2.73 [+0.39, +6.64] |
| Silent | saving-save_old | +1.56 [-4.30, +7.42] | +1.56 [-1.17, +4.30] |

For each opening, the first stream of save_old supplies the fixed hands from up to three Act 2 fights. All three raw networks see the same legal options. Compare the distributions after removing temperature. Top match covers all actions. Play top match restricts the comparison to states with at least two play options. The last two columns separate following a change introduced by search from retaining prior agreement. The reference includes Blend logits and is inherently favorable to Blend.

| Hero | Arm | Menus | KL | Top match | Play top match | Search switches copied | Agreements retained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 3131 | 0.4563 | 73.4% | 67.9% | 0.0% | 100.0% |
| Ironclad | local | 3131 | 0.4602 | 70.7% | 64.9% | 12.7% | 91.2% |
| Ironclad | full | 3131 | 0.4810 | 69.2% | 63.1% | 12.6% | 89.4% |
| Silent | control | 4490 | 0.4584 | 71.1% | 64.1% | 0.0% | 100.0% |
| Silent | local | 4490 | 0.4612 | 68.3% | 61.2% | 11.2% | 91.5% |
| Silent | full | 4490 | 0.4827 | 66.1% | 58.4% | 15.8% | 86.7% |

Relative to Focus, Split increases the KL divergence to the teacher for both heroes. To check actual outcomes, take the first example per opening and category in fights two and three. Adopt means that Split follows a search change. Depart means that Blend and search agree but Split takes a different action. Other means the three choices differ. Try every legal option, with two new streams each for two frozen follow-up policies, Blend and Split without search. Results describe only the selected disagreements.

| Hero | Change | Hands | Branches | Blend | Split | Uniform | Δ clear (pp) | Δ clear × fight score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | adopt | 47 | 1360 | 88.3% | 91.0% | 88.3% | +2.66 [-0.53, +6.38] | +0.0179 |
| Ironclad | depart | 59 | 1504 | 86.4% | 88.1% | 85.0% | +1.69 [-2.97, +6.36] | -0.0073 |
| Ironclad | other | 40 | 1432 | 82.5% | 83.8% | 81.4% | +1.25 [+0.00, +3.12] | -0.0013 |
| Silent | adopt | 56 | 1700 | 72.3% | 71.9% | 69.5% | -0.45 [-5.80, +4.46] | -0.0210 |
| Silent | depart | 63 | 1872 | 84.1% | 85.3% | 81.2% | +1.19 [-1.59, +4.37] | +0.0090 |
| Silent | other | 52 | 2004 | 67.8% | 67.8% | 67.2% | +0.00 [-2.88, +2.88] | -0.0030 |

These 317 menus produced 9,872 branches. Adopting a search change improved the estimated fight clear rate by 2.66 percentage points for Ironclad and reduced it by 0.45 points for Silent. Both paired intervals include zero. Agreement with the teacher alone cannot establish that an action leads to better outcomes.

## Offer-conditioned choices

The [community reference](spirejoy/V8_FORK_RESULTS.md) aggregates 30,624 Ironclad and 25,772 Silent games on v0.111.0. Model fractions are picks per offer. Different routes and survival change which offers appear. Community data only enter the report.

| Card | Community | binary | practice | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 35.8% (59/165) | 56.7% (102/180) | 50.5% (106/210) | 53.0% (105/198) | 51.7% (104/201) | 34.8% (73/210) | 53.7% (109/203) |
| Juggling | 11.1% | 20.3% (37/182) | 16.2% (34/210) | 23.2% (55/237) | 22.2% (52/234) | 20.8% (45/216) | 17.7% (42/237) | 26.2% (59/225) |
| Stoke | 49.7% | 15.0% (3/20) | 17.6% (6/34) | 14.3% (7/49) | 16.4% (9/55) | 17.5% (7/40) | 25.0% (9/36) | 22.7% (10/44) |
| Thrash | 39.7% | 18.2% (4/22) | 32.4% (11/34) | 17.6% (6/34) | 12.8% (5/39) | 19.0% (8/42) | 37.5% (12/32) | 17.1% (7/41) |
| Ironclad skip | — | 23.4% (1432/6110) | 7.9% (570/7180) | 5.8% (448/7772) | 4.5% (356/7908) | 9.0% (698/7715) | 8.7% (655/7547) | 8.9% (688/7723) |
| Acrobatics | 45.0% | 41.0% (59/144) | 52.6% (92/175) | 48.9% (91/186) | 48.4% (88/182) | 48.3% (85/176) | 33.5% (56/167) | 45.4% (79/174) |
| Adrenaline | 76.0% | 28.6% (6/21) | 37.5% (6/16) | 33.3% (12/36) | 37.8% (14/37) | 34.8% (8/23) | 40.6% (13/32) | 52.0% (13/25) |
| Corrosive Wave | 13.0% | 27.3% (6/22) | 54.5% (12/22) | 43.3% (13/30) | 42.9% (15/35) | 40.6% (13/32) | 32.4% (11/34) | 39.5% (15/38) |
| Envenom | 28.1% | 58.3% (7/12) | 31.6% (6/19) | 40.6% (13/32) | 40.5% (15/37) | 58.6% (17/29) | 26.3% (5/19) | 53.6% (15/28) |
| Grand Finale | 3.7% | 11.8% (2/17) | 31.6% (6/19) | 19.4% (6/31) | 15.8% (6/38) | 22.7% (5/22) | 28.0% (7/25) | 21.7% (5/23) |
| Master Planner | 15.2% | 29.4% (5/17) | 25.0% (3/12) | 41.2% (14/34) | 40.5% (17/42) | 44.0% (11/25) | 23.1% (6/26) | 40.7% (11/27) |
| Prepared | 37.7% | 30.8% (150/487) | 56.9% (313/550) | 50.1% (287/573) | 50.7% (305/602) | 47.2% (261/553) | 38.8% (219/565) | 48.3% (269/557) |
| Silent skip | — | 24.5% (1407/5741) | 6.1% (379/6192) | 4.8% (324/6741) | 4.6% (315/6867) | 8.8% (580/6581) | 9.3% (609/6574) | 8.9% (591/6618) |

### Knowledge graph

On 80 menus per hero with unequal graph scores, the raw policy and the runtime graph agree on about half of ranked pairs. Applying the graph directly makes agreement exceed 96% for Split. The change in raw agreement relative to batch 152 is uncertain for both heroes. This test measures ranking behavior. No objective rewards graph agreement.

| Hero | Arm | Raw | With graph | Top card changes | Raw Δ from parent (pp) |
| --- | --- | --- | --- | --- | --- |
| Ironclad | control | 54.6% | 96.0% | 39/80 | +3.75 [-0.21, +8.12] |
| Ironclad | full | 52.9% | 97.7% | 44/80 | +2.08 [-4.17, +8.34] |
| Ironclad | local | 49.8% | 93.8% | 39/80 | -1.04 [-6.67, +4.58] |
| Silent | control | 55.8% | 94.2% | 38/80 | +1.88 [-2.50, +6.88] |
| Silent | full | 53.3% | 96.5% | 47/80 | -0.62 [-4.79, +3.54] |
| Silent | local | 51.0% | 94.8% | 42/80 | -2.92 [-8.33, +2.71] |

For each tracked card in Split’s own runs, the table compares probability mass with the graph disabled, active or amplified. Own and rival contributions in percentage points are averaged across the two insertion orders. A zero bias on the focal card can still reduce its probability when rival cards gain.

| Card | Menus | Zero bias | Higher rival | Mass fell | Off | Own Δ | Rivals Δ | On | 4× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 201 | 65 | 49 | 46 | 34.2% | +34.16 | -16.16 | 52.2% | 53.9% |
| Juggling | 216 | 124 | 82 | 80 | 20.4% | +12.65 | -11.14 | 21.9% | 25.5% |
| Stoke | 40 | 31 | 27 | 26 | 27.1% | +7.54 | -17.19 | 17.5% | 15.1% |
| Thrash | 42 | 26 | 33 | 33 | 42.6% | +7.94 | -30.07 | 20.4% | 14.1% |
| Acrobatics | 176 | 78 | 37 | 34 | 33.1% | +25.51 | -12.64 | 46.0% | 47.1% |
| Adrenaline | 23 | 13 | 6 | 5 | 44.6% | +18.16 | -14.07 | 48.7% | 46.3% |
| Corrosive Wave | 32 | 17 | 6 | 6 | 31.0% | +22.69 | -14.37 | 39.3% | 41.1% |
| Envenom | 29 | 6 | 5 | 4 | 22.8% | +42.53 | -13.01 | 52.3% | 58.1% |
| Grand Finale | 22 | 7 | 12 | 12 | 31.1% | +13.04 | -18.00 | 26.1% | 27.3% |
| Master Planner | 25 | 10 | 9 | 9 | 20.4% | +26.76 | -13.06 | 34.1% | 37.3% |
| Prepared | 553 | 289 | 145 | 139 | 38.9% | +21.80 | -12.67 | 48.0% | 47.1% |

Removing the graph changed at least one sampled pick in 817 of 1,000 Ironclad and 721 of 1,000 Silent runs. For Thrash on the same 42 menus, its own bias contributed +7.94 percentage points while rivals contributed −30.07. Quadrupling the graph multiplier reduced its mean probability further. Master Planner gained probability at both settings. These are diagnostics only. The graph leaves the probability of skipping unchanged on a fixed menu.

## Reproduction

Run from `spirejoy/` in the prepared workspace. Public files contain code and aggregate results. A complete replication needs the local simulator, feature tables, archived self-play, self-trained parent checkpoints and held diagnostic panels. Training expects fresh output directories. The Apple Silicon offline package includes the frozen policies, simulator and instructions in START.md. It leaves the live advisor unchanged.

The frozen control and both initial stage checkpoints are reused. The package includes 18 configurations, verified on both heroes after extraction. The online game assistant stays unchanged.

~~~sh
mkdir -p runs/g112
uv run --locked python g112_bank.py train 6
uv run --locked python g112_bank.py hold 6
uv run --locked python g112_entries.py train 6
uv run --locked --with torch python g112_train.py focus 4
uv run --locked --with torch python g112_train.py split 4
uv run --locked python g112_play.py test 6
uv run --locked python g112_play.py hold 6
uv run --locked --with torch python g112_stages.py 6
uv run --locked --with torch python g112_proof.py
uv run --locked --with torch python g112_audit.py 4
uv run --locked --with torch python g112_transfer.py 4
uv run --locked --with torch python g112_switch.py 3
uv run --locked python g112_panel.py
uv run --locked python g112_receipts.py 6 control local full
uv run --locked python g112_opportunities.py
uv run --locked --with torch python g112_repeat.py 6
uv run --locked --with torch python g112_report.py
uv run --locked --with torch python g112_release.py
~~~
