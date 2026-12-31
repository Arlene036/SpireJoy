# SpireJoy · Scratch 116

Two Transformer towers play the Ironclad and the Silent at A10. One policy builds the deck and fights. A directed graph adjusts the choice between offered cards. A separate rule model scores outcomes at the end of each episode. All learned weights descend from our own random initialization. The training set excludes human play and ratings.

**Research checkpoint.** All 17 configurations had zero full wins on the same 1,000 openings per hero. A win-conditional joy rate cannot be estimated. The 128-batch staged policy cleared Act 1 in 136 Ironclad and 50 Silent runs versus 74 and 33 for victory-only training. When both arms used identical second-stage training, the victory-first control cleared Act 1 in 105 and 39 runs. Additional combat training still leaves most runs short of Act 2. No weights were deployed.

[Technical report](spirejoy/GRAPH116.md) · [Training protocol](spirejoy/GRAPH116_PLAN.md) · [Additional control](spirejoy/GRAPH116_STOP.md) · [Checks](spirejoy/results/graph116-training.json) · [Full starts](spirejoy/results/graph116.json) · [Victory log](spirejoy/GRAPH116_WINS.md)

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
              Shared weights during combat transfer
              control, noorder    live + archive
              local               live only
              full                neither (joint PPO still trains both towers)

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
 TERMINAL       Batches 1–64          J / 2
 RETURN         Batches 65–152        (J + W) / 2
                Batches 153–176       (W + Q) / 2
                Q = .90 K + .10 J   (all four final arms)
                Evaluation          same J and W for every actor
~~~

The graph shifts the relative scores of offered cards through their unmet requirements and available suppliers. Reordering happens inside the take distribution. The network chooses the total probability of taking a card. Turning up the graph gain leaves that total unchanged on the same menu. The card temperature at evaluation is 0.35. A graph built for v0.115.0 is mapped to a v0.111.0 simulator. Unmapped relations contribute no bias.

## Training and credit

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:152}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g116_train.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL.

The [initialization audit](spirejoy/results/graph103-origin.json) recreates 47 tensors. The [first stage](spirejoy/results/graph116-stages.json) removes the run win flag before computing policy advantages. Search can still assess local fight outcomes. The 128-batch pure win and staged references have the same batch count. The pure win policy had too little signal for a main optimizer step in its first 64 batches. The staged policy took 128 steps in that period. The comparison includes this difference in update frequency.

| Policy | Training batches | Signal or intervention |
| --- | --- | --- |
| win64, binary | 64, 128 | Full victory only |
| joy64, practice | 64, 128 | Joy only for 64 batches, then the mixed return |
| parent | 152 | Joint PPO and combat distillation |
| bridge | 128 | Win only for 64 batches, then the same mixed training as practice |
| control | 176 | Shared parameters receive online and archive combat updates |
| local | 176 | Only online combat updates reach shared parameters |
| full | 176 | Both combat transfer phases update combat-private parameters only |
| noorder | 176 | Same as control with the auxiliary stop ordering loss removed |

The four arms use 24 matched batches from the same batch-152 checkpoint. Joint PPO always trains both towers. For the two auxiliary combat phases we suppress selected gradients after clipping and before the Adam step. An online step uses up to 64 combat states. Each of 96 archive steps samples 16 decisions per hero from each of Acts 1 and 2. All examples come from self-play. The offline pool includes wins and losses.

$$
K=\frac{1}{12}\sum_{a=1}^3\sum_{i=1}^4s_{a,i},
\qquad R_{153:176}=\tfrac12(W+0.9K+0.1J).
$$

$s_{a,i}$ is the $i$-th highest fight score among clears of act $a$, padded with zeros. Early death leaves later acts empty. Evaluation uses $J$ for every arm. This is a gameplay proxy with no human preference labels.

$$
L_{\mathrm{main}}=L_{\mathrm{joint}}+0.08L_{\mathrm{cards}}+0.03L_{\mathrm{fight}}+cL_{\mathrm{order}}.
$$

The joint term includes clipped PPO, within-state rollout comparisons, KL against the starting build policy and a combat logit penalty. The remaining terms fit the distribution over cards, compare combat actions and rank skip odds between comparable menus. $c=0.06$ except for noorder, where it is zero. All legal actions including skip remain available. Noorder was added after inspecting the first optimizer replay. Both auxiliary combat phases use full-action KL plus conditional play KL weighted by the teacher's probability of playing a card.

## Results from floor one

Each arm uses the same 1,000 fresh openings per hero. Win rates require full completion. A proxy joy win requires both a win and $J\ge0.70$. Empty win denominators are undefined. Exit size includes losses. Net suffixes disable combat search. Off and boost change the graph gain on full. The saving and save_focus configurations change combat sampling and potion search on full and local, respectively.

| Hero | Contrast | Win-only J | Staged J | Win-only Act 1 | Staged Act 1 | Δ Act 1 | Δ Act 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | joy64 − win64 | 0.1848 | 0.2049 | 76 | 87 | +1.10 [-1.10, +3.30] | +0.20 [+0.00, +0.50] |
| Ironclad | practice − binary | 0.1860 | 0.2263 | 74 | 136 | +6.20 [+3.80, +8.60] | +0.20 [+0.00, +0.50] |
| Silent | joy64 − win64 | 0.2049 | 0.2361 | 29 | 50 | +2.10 [+0.50, +3.80] | -0.10 [-0.30, +0.00] |
| Silent | practice − binary | 0.2057 | 0.2693 | 33 | 50 | +1.70 [-0.10, +3.50] | -0.10 [-0.30, +0.00] |

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 74 | 0 | 0 | 0.0% | 0.0% | — | 0.1860 | 16.6 | 0 |
| binary | Silent | 33 | 1 | 0 | 0.0% | 0.0% | — | 0.2057 | 18.0 | 0 |
| practice | Ironclad | 136 | 2 | 0 | 0.0% | 0.0% | — | 0.2263 | 18.7 | 0 |
| practice | Silent | 50 | 0 | 0 | 0.0% | 0.0% | — | 0.2693 | 19.5 | 0 |
| bridge | Ironclad | 105 | 0 | 0 | 0.0% | 0.0% | — | 0.2034 | 17.4 | 0 |
| bridge | Silent | 39 | 0 | 0 | 0.0% | 0.0% | — | 0.2292 | 18.3 | 0 |
| parent | Ironclad | 189 | 4 | 0 | 0.0% | 0.0% | — | 0.2380 | 19.5 | 0 |
| parent | Silent | 88 | 1 | 0 | 0.0% | 0.0% | — | 0.2767 | 20.2 | 0 |
| control | Ironclad | 226 | 8 | 0 | 0.0% | 0.0% | — | 0.2343 | 20.2 | 0 |
| control | Silent | 111 | 0 | 0 | 0.0% | 0.0% | — | 0.2774 | 20.5 | 0 |
| local | Ironclad | 198 | 4 | 0 | 0.0% | 0.0% | — | 0.2298 | 19.3 | 0 |
| local | Silent | 93 | 3 | 0 | 0.0% | 0.0% | — | 0.2648 | 20.0 | 0 |
| full | Ironclad | 201 | 8 | 0 | 0.0% | 0.0% | — | 0.2347 | 20.2 | 0 |
| full | Silent | 101 | 1 | 0 | 0.0% | 0.0% | — | 0.2717 | 20.4 | 0 |
| noorder | Ironclad | 205 | 11 | 0 | 0.0% | 0.0% | — | 0.2333 | 19.6 | 0 |
| noorder | Silent | 90 | 3 | 0 | 0.0% | 0.0% | — | 0.2773 | 20.2 | 0 |
| control_net | Ironclad | 32 | 0 | 0 | 0.0% | 0.0% | — | 0.1877 | 17.3 | 0 |
| control_net | Silent | 11 | 0 | 0 | 0.0% | 0.0% | — | 0.2250 | 18.6 | 0 |
| local_net | Ironclad | 16 | 0 | 0 | 0.0% | 0.0% | — | 0.1779 | 16.7 | 0 |
| local_net | Silent | 8 | 0 | 0 | 0.0% | 0.0% | — | 0.2103 | 18.2 | 0 |
| full_net | Ironclad | 24 | 0 | 0 | 0.0% | 0.0% | — | 0.1840 | 17.1 | 0 |
| full_net | Silent | 8 | 0 | 0 | 0.0% | 0.0% | — | 0.2180 | 18.3 | 0 |
| off | Ironclad | 183 | 2 | 0 | 0.0% | 0.0% | — | 0.2320 | 19.8 | 1 |
| off | Silent | 97 | 0 | 0 | 0.0% | 0.0% | — | 0.2647 | 20.3 | 0 |
| boost | Ironclad | 207 | 9 | 0 | 0.0% | 0.0% | — | 0.2334 | 20.2 | 0 |
| boost | Silent | 95 | 0 | 0 | 0.0% | 0.0% | — | 0.2701 | 20.4 | 0 |
| save_focus | Ironclad | 224 | 4 | 0 | 0.0% | 0.0% | — | 0.2351 | 19.8 | 0 |
| save_focus | Silent | 126 | 2 | 0 | 0.0% | 0.0% | — | 0.2696 | 20.4 | 0 |
| saving | Ironclad | 251 | 12 | 0 | 0.0% | 0.0% | — | 0.2404 | 20.6 | 0 |
| saving | Silent | 129 | 1 | 0 | 0.0% | 0.0% | — | 0.2794 | 20.7 | 0 |

### Where runs stop

Counts refer to natural openings. Only 6 of the 111 Silent control runs entering Act 2 reached its boss. Improving the boss fight alone would miss most losses in this act.

| Hero | Policy | Act 1 boss | Entered Act 2 | Cleared ≥3 in Act 2 | Act 2 boss | Cleared Act 2 |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 264 | 74 | 58 | 7 | 0 |
| Ironclad | practice | 420 | 136 | 117 | 16 | 2 |
| Ironclad | bridge | 369 | 105 | 92 | 13 | 0 |
| Ironclad | control | 541 | 226 | 181 | 39 | 8 |
| Ironclad | local | 518 | 198 | 159 | 31 | 4 |
| Ironclad | full | 542 | 201 | 169 | 43 | 8 |
| Ironclad | noorder | 552 | 205 | 173 | 47 | 11 |
| Ironclad | saving | 582 | 251 | 203 | 49 | 12 |
| Silent | binary | 168 | 33 | 26 | 2 | 1 |
| Silent | practice | 255 | 50 | 39 | 5 | 0 |
| Silent | bridge | 223 | 39 | 22 | 2 | 0 |
| Silent | control | 392 | 111 | 79 | 6 | 0 |
| Silent | local | 364 | 93 | 61 | 8 | 3 |
| Silent | full | 398 | 101 | 70 | 10 | 1 |
| Silent | noorder | 369 | 90 | 69 | 12 | 3 |
| Silent | saving | 417 | 129 | 94 | 9 | 1 |

### Paired comparisons

Intervals resample paired openings. Training uncertainty across initializations remains unknown. Practice and bridge use identical second-stage training budgets after different early feedback. Training on victory alone produced zero first-stage policy updates, so this comparison includes a difference in effective optimizer steps.

| Difference | Hero | Act 1 (pp) | Act 2 (pp) | J × 100 |
| --- | --- | --- | --- | --- |
| practice-bridge | Ironclad | +3.10 [+0.50, +5.80] | +0.20 [+0.00, +0.50] | +2.29 [+1.71, +2.87] |
| practice-bridge | Silent | +1.10 [-0.60, +2.90] | +0.00 [+0.00, +0.00] | +4.01 [+3.34, +4.68] |
| practice-binary | Ironclad | +6.20 [+3.80, +8.60] | +0.20 [+0.00, +0.50] | +4.03 [+3.44, +4.62] |
| practice-binary | Silent | +1.70 [-0.10, +3.50] | -0.10 [-0.30, +0.00] | +6.37 [+5.73, +7.04] |
| local-control | Ironclad | -2.80 [-5.60, +0.30] | -0.40 [-1.10, +0.30] | -0.45 [-0.96, +0.08] |
| local-control | Silent | -1.80 [-4.20, +0.50] | +0.30 [+0.00, +0.70] | -1.26 [-1.84, -0.68] |
| full-local | Ironclad | +0.30 [-2.60, +3.20] | +0.40 [-0.20, +1.00] | +0.50 [-0.06, +1.05] |
| full-local | Silent | +0.80 [-1.50, +3.10] | -0.20 [-0.50, +0.00] | +0.69 [+0.09, +1.30] |
| full-control | Ironclad | -2.50 [-5.60, +0.70] | +0.00 [-0.70, +0.80] | +0.04 [-0.49, +0.61] |
| full-control | Silent | -1.00 [-3.30, +1.30] | +0.10 [+0.00, +0.30] | -0.56 [-1.12, +0.01] |
| noorder-control | Ironclad | -2.10 [-4.80, +0.70] | +0.30 [-0.50, +1.10] | -0.10 [-0.56, +0.36] |
| noorder-control | Silent | -2.10 [-4.30, +0.10] | +0.30 [+0.00, +0.70] | -0.01 [-0.52, +0.50] |
| full-parent | Ironclad | +1.20 [-1.60, +4.00] | +0.40 [-0.30, +1.10] | -0.33 [-0.90, +0.27] |
| full-parent | Silent | +1.30 [-0.80, +3.50] | +0.00 [-0.30, +0.30] | -0.49 [-1.08, +0.12] |
| full-off | Ironclad | +1.80 [-0.90, +4.40] | +0.60 [+0.00, +1.30] | +0.27 [-0.17, +0.71] |
| full-off | Silent | +0.40 [-1.60, +2.40] | +0.10 [+0.00, +0.30] | +0.70 [+0.28, +1.13] |
| boost-full | Ironclad | +0.60 [-1.50, +2.70] | +0.10 [-0.50, +0.70] | -0.13 [-0.45, +0.19] |
| boost-full | Silent | -0.60 [-2.00, +0.70] | -0.10 [-0.30, +0.00] | -0.17 [-0.41, +0.07] |
| full-full_net | Ironclad | +17.70 [+15.20, +20.20] | +0.80 [+0.30, +1.40] | +5.07 [+4.53, +5.62] |
| full-full_net | Silent | +9.30 [+7.40, +11.20] | +0.10 [+0.00, +0.30] | +5.38 [+4.79, +6.02] |
| full_net-control_net | Ironclad | -0.80 [-2.20, +0.50] | +0.00 [+0.00, +0.00] | -0.37 [-0.80, +0.06] |
| full_net-control_net | Silent | -0.30 [-1.10, +0.50] | +0.00 [+0.00, +0.00] | -0.71 [-1.21, -0.19] |
| saving-full | Ironclad | +5.00 [+1.90, +8.10] | +0.40 [-0.40, +1.30] | +0.56 [-0.03, +1.12] |
| saving-full | Silent | +2.80 [+0.20, +5.30] | +0.00 [-0.30, +0.30] | +0.77 [+0.17, +1.35] |

## Draft behavior

[Community reference](spirejoy/V8_FORK_RESULTS.md) from the Spire Codex v0.111.0 aggregates of 30,624 Ironclad and 25,772 Silent runs. These are descriptive counts. Models can encounter different menus and reach different floors. Percentages use picks per offer and skips per draft.

| Card | Community | binary | practice | bridge | control | local | full | noorder | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 39.2% (76/194) | 55.1% (134/243) | 38.4% (84/219) | 49.0% (120/245) | 49.8% (116/233) | 52.7% (136/258) | 49.2% (118/240) | 40.0% (100/250) | 55.3% (141/255) |
| Juggling | 11.1% | 26.4% (53/201) | 15.0% (37/246) | 14.2% (34/240) | 23.7% (58/245) | 19.7% (48/244) | 22.2% (54/243) | 17.0% (44/259) | 20.2% (50/247) | 27.9% (67/240) |
| Stoke | 49.7% | 9.4% (3/32) | 26.5% (9/34) | 12.9% (4/31) | 22.0% (9/41) | 22.2% (12/54) | 27.6% (16/58) | 18.0% (9/50) | 29.8% (14/47) | 22.0% (11/50) |
| Thrash | 39.7% | 14.3% (3/21) | 12.0% (3/25) | 5.3% (1/19) | 20.4% (11/54) | 20.0% (8/40) | 20.8% (10/48) | 29.5% (18/61) | 33.3% (14/42) | 16.7% (9/54) |
| Ironclad skip | — | 24.3% (1514/6237) | 8.0% (582/7267) | 21.2% (1483/7003) | 4.9% (400/8213) | 9.7% (764/7912) | 4.7% (382/8076) | 8.5% (689/8138) | 4.8% (376/7870) | 4.8% (390/8149) |
| Acrobatics | 45.0% | 34.2% (55/161) | 48.3% (87/180) | 36.5% (69/189) | 46.3% (94/203) | 46.5% (87/187) | 47.4% (93/196) | 53.5% (108/202) | 24.9% (47/189) | 50.8% (101/199) |
| Adrenaline | 76.0% | 21.1% (4/19) | 65.0% (13/20) | 23.5% (4/17) | 58.5% (24/41) | 43.8% (14/32) | 44.1% (15/34) | 64.5% (20/31) | 46.9% (15/32) | 41.9% (13/31) |
| Corrosive Wave | 13.0% | 28.6% (4/14) | 59.1% (13/22) | 36.8% (7/19) | 40.0% (14/35) | 50.0% (12/24) | 55.2% (16/29) | 43.5% (10/23) | 25.9% (7/27) | 63.6% (21/33) |
| Envenom | 28.1% | 25.0% (5/20) | 42.9% (9/21) | 20.8% (5/24) | 40.0% (10/25) | 46.2% (12/26) | 35.3% (12/34) | 41.4% (12/29) | 14.3% (5/35) | 40.0% (12/30) |
| Grand Finale | 3.7% | 14.3% (2/14) | 4.8% (1/21) | 26.3% (5/19) | 15.6% (5/32) | 5.0% (1/20) | 10.5% (4/38) | 21.2% (7/33) | 25.0% (7/28) | 26.3% (10/38) |
| Master Planner | 15.2% | 33.3% (5/15) | 16.7% (3/18) | 28.6% (4/14) | 24.2% (8/33) | 20.6% (7/34) | 24.0% (6/25) | 21.2% (7/33) | 29.2% (7/24) | 40.7% (11/27) |
| Prepared | 37.7% | 32.1% (159/495) | 59.6% (322/540) | 38.7% (196/507) | 54.5% (322/591) | 49.1% (286/582) | 53.7% (311/579) | 55.5% (328/591) | 45.5% (264/580) | 53.1% (309/582) |
| Silent skip | — | 24.0% (1337/5566) | 6.6% (400/6030) | 23.5% (1377/5872) | 4.9% (328/6725) | 9.0% (591/6549) | 5.0% (335/6690) | 5.2% (340/6592) | 5.4% (354/6612) | 4.8% (317/6614) |

### What changes the draft policy?

At each of 24 batches, evaluate the same 160 menus per hero at four boundaries. Each cell shows cumulative change in skip mass (pp), mean total variation × 100 per batch and cumulative top-action flips. A single menu can flip repeatedly. The three cumulative changes sum to the final movement.

| Hero | Arm | Skip at start | Joint update | Live KL | Archive KL | Skip at end |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 5.7% | -2.01 / 0.70 / 56 | +1.16 / 1.23 / 114 | -1.03 / 1.27 / 123 | 3.8% |
| Ironclad | local | 5.7% | -8.89 / 1.00 / 60 | +11.63 / 1.73 / 117 | +0.00 / 0.00 / 0 | 8.4% |
| Ironclad | full | 5.7% | -1.70 / 0.64 / 58 | +0.00 / 0.00 / 0 | +0.00 / 0.00 / 0 | 4.0% |
| Ironclad | noorder | 5.7% | -7.13 / 0.79 / 54 | +11.16 / 1.84 / 105 | -2.81 / 1.75 / 117 | 6.9% |
| Silent | control | 4.1% | +0.40 / 0.54 / 28 | +0.24 / 1.01 / 62 | -0.41 / 1.09 / 64 | 4.4% |
| Silent | local | 4.1% | -3.71 / 0.75 / 63 | +8.49 / 1.40 / 121 | +0.00 / 0.00 / 0 | 8.9% |
| Silent | full | 4.1% | +0.46 / 0.49 / 39 | +0.00 / 0.00 / 0 | +0.00 / 0.00 / 0 | 4.6% |
| Silent | noorder | 4.1% | -3.49 / 0.64 / 34 | +5.87 / 1.36 / 97 | -2.13 / 1.27 / 92 | 4.4% |

On this panel, both reference continuations must agree on the sign of skipping versus drawing uniformly from the offers. AUC measures how often a skip-favorable menu has higher skip probability than a take-favorable menu of equal width. Intervals resample menus, keeping all comparisons involving one menu together.

| Hero | Arm | Prefer skip | Prefer card | AUC × 100 | Δ vs control |
| --- | --- | --- | --- | --- | --- |
| Ironclad | control | 16 | 79 | +68.83 [+53.24, +83.66] | +0.00 [+0.00, +0.00] |
| Ironclad | local | 16 | 79 | +55.85 [+41.67, +69.32] | -12.97 [-28.02, +2.26] |
| Ironclad | full | 16 | 79 | +70.97 [+55.33, +84.79] | +2.14 [-6.41, +9.26] |
| Ironclad | noorder | 16 | 79 | +60.52 [+44.48, +75.21] | -8.31 [-23.21, +5.94] |
| Silent | control | 23 | 68 | +65.47 [+51.91, +78.74] | +0.00 [+0.00, +0.00] |
| Silent | local | 23 | 68 | +46.29 [+30.94, +62.17] | -19.18 [-34.25, -3.65] |
| Silent | full | 23 | 68 | +64.58 [+50.81, +77.77] | -0.90 [-6.61, +5.00] |
| Silent | noorder | 23 | 68 | +59.08 [+44.35, +73.77] | -6.39 [-17.36, +4.30] |

### Graph effects and follow-through

On full’s natural draft states, average both possible orders of enabling the bias on a card and enabling the bias on its competitors. Only the ranking among cards changes. This decomposition measures direct effects at inference.

| Hero | Card | Menus | Off | On | Own (pp) | Others (pp) | Zero own bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | BLOODLETTING | 258 | 37.9% | 56.1% | +35.35 | -17.15 | 77 |
| Ironclad | JUGGLING | 243 | 20.0% | 22.6% | +15.69 | -13.10 | 118 |
| Ironclad | STOKE | 58 | 29.4% | 29.4% | +22.51 | -22.45 | 31 |
| Ironclad | THRASH | 48 | 33.1% | 20.9% | +9.19 | -21.38 | 32 |
| Silent | ACROBATICS | 196 | 30.1% | 46.3% | +28.61 | -12.40 | 82 |
| Silent | ADRENALINE | 34 | 45.9% | 41.5% | +21.25 | -25.71 | 17 |
| Silent | CORROSIVE_WAVE | 29 | 33.3% | 48.8% | +41.32 | -25.84 | 7 |
| Silent | ENVENOM | 34 | 21.3% | 40.5% | +38.72 | -19.56 | 9 |
| Silent | GRAND_FINALE | 38 | 30.9% | 22.9% | +10.83 | -18.79 | 14 |
| Silent | MASTER_PLANNER | 25 | 19.0% | 29.5% | +24.75 | -14.19 | 12 |
| Silent | PREPARED | 579 | 43.8% | 54.1% | +24.03 | -13.73 | 280 |

An independent fork panel holds the continuation policy fixed. Only the first qualifying draft with graph total variation of at least 0.10 is changed. Every legal option receives two new continuations. The factual replay is excluded.

| Hero | Contrast | Menus | Branches | Flips | Mean TV | Δ peak (pp) | Δ three (pp) | Δ return × 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | boost-full | 96 | 768 | 4 | 8.9% | +8.19 [+6.14, +10.37] | -1.04 [-2.03, -0.14] | -0.10 [-0.22, +0.01] |
| Ironclad | full-off | 96 | 768 | 46 | 48.8% | +36.21 [+32.44, +39.92] | -1.79 [-4.59, +1.05] | -0.10 [-0.42, +0.24] |
| Silent | boost-full | 86 | 688 | 2 | 12.1% | +11.68 [+9.03, +14.50] | +0.22 [-0.40, +0.89] | +0.09 [-0.02, +0.24] |
| Silent | full-off | 86 | 688 | 41 | 43.2% | +33.39 [+29.46, +37.16] | -2.13 [-5.37, +1.29] | +0.02 [-0.24, +0.27] |

The two contrasts per hero reuse the same branches. Increasing the graph gain from 1 to 4 mostly sharpened existing preferences. The top action changed in only 4 of 96 Ironclad and 2 of 86 Silent menus. These interventions measure ranking at inference. They cannot establish that the network learned the underlying relations.

### Combat evidence

A multi-hit play, two copies of one card and reuse of a single instance have different meanings. The diagnostic counts turns. Name only excludes every turn with a repeated instance. A supported hit requires a resource link from a different instance into the repeated play.

| Hero | Arm | Active turns | Multiple hits | Same name | Name only | Same instance | Repeat hit | Supported hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 39801 | 5957 | 15619 | 15434 | 185 | 134 | 32 |
| Ironclad | local | 38603 | 5799 | 15739 | 15546 | 193 | 143 | 35 |
| Ironclad | full | 39267 | 5742 | 15690 | 15485 | 205 | 144 | 28 |
| Ironclad | noorder | 39721 | 5926 | 15948 | 15746 | 202 | 139 | 30 |
| Silent | control | 37852 | 3451 | 21236 | 21086 | 150 | 121 | 23 |
| Silent | local | 37299 | 3294 | 20965 | 20791 | 174 | 133 | 27 |
| Silent | full | 37873 | 3586 | 21010 | 20843 | 167 | 136 | 38 |
| Silent | noorder | 37596 | 3301 | 21421 | 21235 | 186 | 145 | 35 |

### Transfer to later fights

These independent Act 2 resets use 64 openings per hero and four policy streams per opening. They never enter the full-run win rate.

| Hero | Arm | Rollouts | First | Three | Reached boss | Act 2 clear | Finished suffix | Fight mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control_net | 256 | 256 | 112 | 8 | 1 | 0 | 0.352 |
| Ironclad | local_net | 256 | 256 | 102 | 10 | 1 | 0 | 0.354 |
| Ironclad | full_net | 256 | 255 | 100 | 16 | 2 | 0 | 0.344 |
| Ironclad | control | 256 | 256 | 226 | 50 | 12 | 0 | 0.415 |
| Ironclad | local | 256 | 256 | 215 | 68 | 11 | 0 | 0.406 |
| Ironclad | full | 256 | 256 | 220 | 59 | 10 | 0 | 0.405 |
| Ironclad | save_focus | 256 | 256 | 223 | 62 | 19 | 0 | 0.402 |
| Ironclad | saving | 256 | 256 | 219 | 58 | 11 | 0 | 0.398 |
| Silent | control_net | 256 | 241 | 78 | 3 | 0 | 0 | 0.405 |
| Silent | local_net | 256 | 245 | 68 | 0 | 0 | 0 | 0.391 |
| Silent | full_net | 256 | 246 | 70 | 2 | 0 | 0 | 0.388 |
| Silent | control | 256 | 255 | 179 | 24 | 7 | 0 | 0.445 |
| Silent | local | 256 | 256 | 183 | 35 | 7 | 0 | 0.450 |
| Silent | full | 256 | 256 | 172 | 29 | 7 | 0 | 0.439 |
| Silent | save_focus | 256 | 256 | 174 | 31 | 9 | 0 | 0.447 |
| Silent | saving | 256 | 256 | 175 | 25 | 10 | 0 | 0.441 |

## Reproduction

Run from the spirejoy directory in the prepared local environment with the simulator, self-trained upstream checkpoints, archived self-play and diagnostic panels. Keep the destination training directories empty. The public repository contains code and aggregates. The local Apple Silicon evaluation archive includes replayable policies and START.md. The in-game advisor is unchanged.

~~~sh
mkdir -p runs/g116
uv run --locked python g113_bank.py 6 train hold
uv run --locked python g113_repeat_pairs.py 6
uv run --locked python g114_bank.py 6
uv run --locked --with torch python g116_train.py control 3
uv run --locked --with torch python g116_train.py local 3
uv run --locked --with torch python g116_train.py full 3
uv run --locked --with torch python g116_shadow.py 3
uv run --locked --with torch python g116_ablation.py 3
uv run --locked python g116_play.py test 6
uv run --locked python g116_eval.py 4
uv run --locked python g116_eval.py 4 noorder
uv run --locked python g116_play.py hold 6
uv run --locked --with torch python g116_stages.py 6
uv run --locked --with torch python g116_proof.py
uv run --locked --with torch python g116_audit.py 4
uv run --locked --with torch python g116_transfer.py 5
uv run --locked python g116_panel.py
uv run --locked python g116_decisions.py 5
uv run --locked python g116_consistency.py
uv run --locked python g116_receipts.py 6 control local full noorder
uv run --locked python g116_opportunities.py
uv run --locked python g116_activation.py 4
uv run --locked python g116_context.py
uv run --locked python g116_pool.py
uv run --locked python g116_repeat.py 4
uv run --locked --with torch python g116_report.py
uv run --locked python g116_winlog.py
uv run --locked --with torch python g116_release.py
~~~
