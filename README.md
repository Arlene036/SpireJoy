# SpireJoy · Scratch 115

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. A directed knowledge graph changes how the policy ranks offered cards. A separate rule model evaluates observed battles at run end. Both heroes share weights. The project trains from random initialization without author policy weights, human gameplay decisions or player ratings.

**Research checkpoint.** All policies start from the same random initialization or its self-trained descendants. No author checkpoint is used. At A10 the two-stage batch-128 agent clears Act 1 in 133 Ironclad and 56 Silent runs out of 1,000 per hero, compared with 63 and 22 under victory-only training. The batch-176 policies still lack reliable full-run wins. The live advisor is unchanged.

[Technical report](spirejoy/GRAPH115.md) · [Protocol](spirejoy/GRAPH115_PLAN.md) · [Training checks](spirejoy/results/graph115-training.json) · [Terminal results](spirejoy/results/graph115.json) · [Victory log](spirejoy/GRAPH115_WINS.md)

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
                L4 = recent fights weighted with a 4-fight half-life
                              ↓
 TERMINAL       Batches 1–64          J / 2
 RETURN         Batches 65–152        (J + W) / 2
                Batches 153–176       (W + Q) / 2
                Mean Q = J   |   Focus Q = .90 K + .10 J   |   Late Q = L4
                Evaluation          same J and W for every actor
~~~

The graph shifts the relative scores of offered cards through their unmet requirements and available suppliers. Reordering happens inside the take distribution. The network chooses the total probability of taking a card. Turning up the graph gain leaves that total unchanged on the same menu. The card temperature at evaluation is 0.35. A graph built for v0.115.0 is mapped to a v0.111.0 simulator. Unmapped relations contribute no bias.

## Training and credit

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:152}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g115_train.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL.

The [initialization audit](spirejoy/results/graph103-origin.json) recreates 47 tensors. The [first stage](spirejoy/results/graph115-stages.json) removes the run win flag before computing policy advantages. Search can still assess local fight outcomes. The 128-batch pure win and staged references have the same batch count. The pure win policy had too little signal for a main optimizer step in its first 64 batches. The staged policy took 128 steps in that period. The comparison includes this difference in update frequency.

| Policy | Training batches | Signal or intervention |
| --- | --- | --- |
| win64, binary | 64, 128 | Full victory only |
| joy64, practice | 64, 128 | Joy only for 64 batches, then the mixed return |
| parent | 152 | Joint PPO and combat distillation |
| bridge | 128 | Win only for 64 batches, then the same mixed training as practice |
| control | 176 | Mean, equal fight weights |
| local | 176 | Focus, four cleared fights per act with zero padding |
| full | 176 | Late, exponential decay over observed fights |

### Two controlled comparisons

The [batch-one experiment](spirejoy/g115_start.py) enables the full win term from the random start. Neither the 2,048 main trajectories nor the 4,357 fork trajectories yield a full victory in batches 1–64. With zero win signal, both objectives give identical results on every sampled batch. All 47 final tensors and the Adam state match exactly. The two schedules therefore share a continuation. This is a single initialization.

The [delayed Joy arm](spirejoy/g115_bridge.py) uses only victory in the first 64 batches and switches to exactly the same training setup as practice for batches 65–128. Each second stage uses the same opening plan, sampler, joint loss, 128 main steps and 3,072 online distillation steps. Each retains its own optimizer history. The comparison includes the effect of receiving more nonzero gradients early.

All three batch-176 policies start from the same self-trained batch-152 weights with reset optimizers. Each batch uses 48 online distillation steps and 96 replay steps. Each replay step takes 16 Act 1 and 16 Act 2 decisions per hero, including defeats. A frozen self-trained policy supplies the first 128 Act 2 entries per hero from training openings. Search yields 11,667 Ironclad and 15,695 Silent multi-action states. Distillation removes the sampling temperature. Only the terminal return varies between the three arms.
$$
q_b=.35B_b+.30L_b+.20F_b+.15E_b,\qquad
L_4=\frac{\sum_{b=1}^{N}2^{-(N-b)/4}q_b}{\sum_{b=1}^{N}2^{-(N-b)/4}},
\quad K=\frac1{12}\sum_{a=1}^{3}\sum_{i=1}^4 q^{\rm clear}_{a,(i)}
$$

$$
R_{153:176}=\frac{W+Q}{2},\qquad
Q=\begin{cases}
J & \text{Mean (control)}\\
.90 K+.10 J & \text{Focus (local)}\\
L_4 & \text{Late (full)}
\end{cases}
$$

[Focus](spirejoy/joyrm/earned111.py) uses the best four cleared fight scores in each act, padding missing slots with zeros. [Late](spirejoy/joyrm/late115.py) weights all observed fights, including the last defeat, with a half-life of four encounters. Empty runs score zero. Evaluation always uses the unweighted mean $J$. The graph changes ranks among legal cards while preserving total take probability. No graph term enters the reward.

| Arm | Early steps | Later starts | Later steps | KL updates | Menus | Options | Branches | Branch wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bridge | 0 | 1024 | 128 | 3072 | 1024 | 4142 | 11846 | 20 |
| practice | 128 | 1024 | 128 | 3072 | 1024 | 4141 | 11848 | 14 |

## Results from floor one

Each setting plays the same 1,000 fresh openings per hero. The intervals reflect differences across paired openings, with one training initialization. A joy win requires victory and $J\ge0.70$. A dash denotes an undefined conditional ratio. The rule proxy has no human validation.

| Hero | Contrast | Win-only J | Staged J | Win-only Act 1 | Staged Act 1 | Δ Act 1 | Δ Act 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | joy64 − win64 | 0.1839 | 0.2050 | 67 | 96 | +2.90 [+0.70, +5.10] | +0.00 [-0.50, +0.50] |
| Ironclad | practice − binary | 0.1852 | 0.2272 | 63 | 133 | +7.00 [+4.60, +9.40] | +0.20 [-0.30, +0.70] |
| Silent | joy64 − win64 | 0.2090 | 0.2339 | 21 | 35 | +1.40 [+0.10, +2.70] | +0.10 [+0.00, +0.30] |
| Silent | practice − binary | 0.2093 | 0.2678 | 22 | 56 | +3.40 [+1.80, +5.00] | +0.00 [+0.00, +0.00] |

With identical second-stage training, practice clears Act 1 in 13.3% and 5.6% of runs against 10.1% and 3.2% for bridge. Paired gains are +3.2 and +2.4 percentage points. Both arms record four Ironclad and zero Silent Act 2 clears. Across the 16 configurations, 32,000 attempts share just 1,000 opening seeds per hero. There are no full wins and the conditional joy-win rate is undefined.

The two batch-64 checkpoints appear above. Below, a suffix of _net disables tactical search. The off and boost arms set the Late graph coefficient to zero and four. The save_focus and saving arms change combat temperature and potion estimates together on Focus and Late.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 63 | 2 | 0 | 0.0% | 0.0% | — | 0.1852 | 16.6 | 0 |
| binary | Silent | 22 | 0 | 0 | 0.0% | 0.0% | — | 0.2093 | 18.0 | 0 |
| practice | Ironclad | 133 | 4 | 0 | 0.0% | 0.0% | — | 0.2272 | 18.8 | 0 |
| practice | Silent | 56 | 0 | 0 | 0.0% | 0.0% | — | 0.2678 | 19.6 | 0 |
| bridge | Ironclad | 101 | 4 | 0 | 0.0% | 0.0% | — | 0.2010 | 17.4 | 0 |
| bridge | Silent | 32 | 0 | 0 | 0.0% | 0.0% | — | 0.2230 | 18.2 | 0 |
| parent | Ironclad | 215 | 10 | 0 | 0.0% | 0.0% | — | 0.2386 | 19.7 | 0 |
| parent | Silent | 97 | 1 | 0 | 0.0% | 0.0% | — | 0.2769 | 20.3 | 0 |
| control | Ironclad | 214 | 11 | 0 | 0.0% | 0.0% | — | 0.2368 | 20.1 | 0 |
| control | Silent | 116 | 2 | 0 | 0.0% | 0.0% | — | 0.2759 | 20.5 | 0 |
| local | Ironclad | 232 | 14 | 0 | 0.0% | 0.0% | — | 0.2362 | 20.3 | 0 |
| local | Silent | 107 | 6 | 0 | 0.0% | 0.0% | — | 0.2750 | 20.4 | 0 |
| full | Ironclad | 218 | 7 | 0 | 0.0% | 0.0% | — | 0.2400 | 19.9 | 0 |
| full | Silent | 98 | 2 | 0 | 0.0% | 0.0% | — | 0.2785 | 20.5 | 0 |
| control_net | Ironclad | 41 | 0 | 0 | 0.0% | 0.0% | — | 0.1843 | 17.3 | 0 |
| control_net | Silent | 10 | 0 | 0 | 0.0% | 0.0% | — | 0.2294 | 18.6 | 0 |
| local_net | Ironclad | 35 | 0 | 0 | 0.0% | 0.0% | — | 0.1812 | 17.3 | 0 |
| local_net | Silent | 13 | 0 | 0 | 0.0% | 0.0% | — | 0.2281 | 18.6 | 0 |
| full_net | Ironclad | 35 | 0 | 0 | 0.0% | 0.0% | — | 0.1866 | 17.2 | 0 |
| full_net | Silent | 12 | 0 | 0 | 0.0% | 0.0% | — | 0.2305 | 18.7 | 0 |
| off | Ironclad | 180 | 12 | 0 | 0.0% | 0.0% | — | 0.2339 | 19.7 | 0 |
| off | Silent | 100 | 1 | 0 | 0.0% | 0.0% | — | 0.2768 | 20.4 | 0 |
| boost | Ironclad | 219 | 8 | 0 | 0.0% | 0.0% | — | 0.2363 | 19.8 | 0 |
| boost | Silent | 107 | 2 | 0 | 0.0% | 0.0% | — | 0.2749 | 20.5 | 0 |
| save_focus | Ironclad | 264 | 13 | 0 | 0.0% | 0.0% | — | 0.2433 | 20.7 | 0 |
| save_focus | Silent | 143 | 1 | 0 | 0.0% | 0.0% | — | 0.2860 | 21.0 | 0 |
| saving | Ironclad | 243 | 14 | 0 | 0.0% | 0.0% | — | 0.2423 | 20.3 | 0 |
| saving | Silent | 141 | 4 | 0 | 0.0% | 0.0% | — | 0.2905 | 20.9 | 0 |

| Difference | Hero | Act 1 (pp) | Act 2 (pp) | J × 100 |
| --- | --- | --- | --- | --- |
| practice-bridge | Ironclad | +3.20 [+0.70, +5.80] | +0.00 [-0.60, +0.50] | +2.62 [+2.03, +3.21] |
| practice-bridge | Silent | +2.40 [+0.80, +4.10] | +0.00 [+0.00, +0.00] | +4.49 [+3.86, +5.12] |
| bridge-binary | Ironclad | +3.80 [+1.60, +6.00] | +0.20 [-0.20, +0.60] | +1.58 [+1.04, +2.13] |
| bridge-binary | Silent | +1.00 [-0.40, +2.40] | +0.00 [+0.00, +0.00] | +1.37 [+0.74, +1.98] |
| practice-binary | Ironclad | +7.00 [+4.60, +9.40] | +0.20 [-0.30, +0.70] | +4.20 [+3.63, +4.81] |
| practice-binary | Silent | +3.40 [+1.80, +5.00] | +0.00 [+0.00, +0.00] | +5.85 [+5.23, +6.50] |
| local-control | Ironclad | +1.80 [-0.90, +4.60] | +0.30 [-0.70, +1.20] | -0.06 [-0.51, +0.40] |
| local-control | Silent | -0.90 [-3.30, +1.30] | +0.40 [-0.10, +1.00] | -0.09 [-0.58, +0.42] |
| full-local | Ironclad | -1.40 [-4.30, +1.70] | -0.70 [-1.60, +0.10] | +0.38 [-0.11, +0.90] |
| full-local | Silent | -0.90 [-3.10, +1.20] | -0.40 [-1.00, +0.10] | +0.35 [-0.16, +0.90] |
| full-control | Ironclad | +0.40 [-2.30, +3.20] | -0.40 [-1.20, +0.30] | +0.32 [-0.19, +0.81] |
| full-control | Silent | -1.80 [-3.90, +0.40] | +0.00 [-0.40, +0.40] | +0.26 [-0.23, +0.76] |
| full-parent | Ironclad | +0.30 [-2.70, +3.20] | -0.30 [-1.00, +0.40] | +0.14 [-0.39, +0.65] |
| full-parent | Silent | +0.10 [-2.10, +2.30] | +0.10 [-0.20, +0.50] | +0.16 [-0.38, +0.75] |
| full-off | Ironclad | +3.80 [+1.10, +6.40] | -0.50 [-1.30, +0.20] | +0.61 [+0.13, +1.06] |
| full-off | Silent | -0.20 [-2.30, +1.80] | +0.10 [-0.20, +0.50] | +0.17 [-0.24, +0.56] |
| boost-full | Ironclad | +0.10 [-2.00, +2.40] | +0.10 [-0.50, +0.80] | -0.37 [-0.69, -0.03] |
| boost-full | Silent | +0.90 [-0.50, +2.40] | +0.00 [-0.40, +0.40] | -0.37 [-0.64, -0.09] |
| full-full_net | Ironclad | +18.30 [+15.60, +20.90] | +0.70 [+0.30, +1.30] | +5.34 [+4.78, +5.90] |
| full-full_net | Silent | +8.60 [+6.70, +10.60] | +0.20 [+0.00, +0.50] | +4.80 [+4.20, +5.43] |
| full_net-local_net | Ironclad | +0.00 [-1.50, +1.50] | +0.00 [+0.00, +0.00] | +0.54 [+0.13, +0.95] |
| full_net-local_net | Silent | -0.10 [-1.10, +0.80] | +0.00 [+0.00, +0.00] | +0.25 [-0.25, +0.73] |
| saving-full | Ironclad | +2.50 [-0.60, +5.70] | +0.70 [+0.00, +1.50] | +0.23 [-0.33, +0.82] |
| saving-full | Silent | +4.30 [+1.80, +6.70] | +0.20 [-0.30, +0.70] | +1.19 [+0.57, +1.80] |
| saving-save_focus | Ironclad | -2.10 [-5.00, +0.80] | +0.10 [-0.80, +1.00] | -0.10 [-0.60, +0.39] |
| saving-save_focus | Silent | -0.20 [-2.60, +2.20] | +0.30 [+0.00, +0.70] | +0.45 [-0.05, +0.97] |

| Hero | Arm | Boss 1 seen | Act 1 | One fight in Act 2 | Boss 2 seen | Act 2 | Boss 3 seen | Wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 518 | 214 | 214 | 42 | 11 | 3 | 0 |
| Ironclad | local | 538 | 232 | 232 | 53 | 14 | 2 | 0 |
| Ironclad | full | 526 | 218 | 218 | 40 | 7 | 2 | 0 |
| Ironclad | save_focus | 587 | 264 | 263 | 54 | 13 | 2 | 0 |
| Ironclad | saving | 566 | 243 | 243 | 47 | 14 | 2 | 0 |
| Silent | control | 401 | 116 | 116 | 8 | 2 | 0 | 0 |
| Silent | local | 378 | 107 | 107 | 11 | 6 | 1 | 0 |
| Silent | full | 372 | 98 | 98 | 11 | 2 | 2 | 0 |
| Silent | save_focus | 454 | 143 | 143 | 11 | 1 | 1 | 0 |
| Silent | saving | 426 | 141 | 141 | 18 | 4 | 2 | 0 |

## Drafting and execution

The [community reference](spirejoy/V8_FORK_RESULTS.md) aggregates 30,624 Ironclad and 25,772 Silent games on v0.111.0. Model fractions are picks per offer. Different routes and survival change which offers appear. Community data only enter the report.

| Card | Community | binary | practice | bridge | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 33.7% (57/169) | 52.1% (125/240) | 41.2% (89/216) | 48.8% (123/252) | 45.3% (117/258) | 55.6% (135/243) | 39.0% (96/246) | 53.4% (127/238) |
| Juggling | 11.1% | 29.2% (50/171) | 15.0% (31/206) | 24.4% (47/193) | 22.5% (51/227) | 19.1% (46/241) | 17.0% (37/218) | 14.9% (31/208) | 24.0% (53/221) |
| Stoke | 49.7% | 8.3% (2/24) | 29.5% (13/44) | 32.4% (11/34) | 32.6% (14/43) | 25.0% (13/52) | 25.5% (14/55) | 32.8% (20/61) | 23.2% (13/56) |
| Thrash | 39.7% | 9.1% (2/22) | 27.0% (10/37) | 24.0% (6/25) | 22.2% (10/45) | 25.6% (11/43) | 20.5% (9/44) | 38.5% (15/39) | 18.8% (9/48) |
| Ironclad skip | — | 23.9% (1484/6220) | 8.1% (595/7390) | 20.8% (1451/6963) | 4.6% (380/8247) | 4.3% (362/8470) | 5.9% (489/8229) | 6.4% (507/7971) | 6.0% (490/8168) |
| Acrobatics | 45.0% | 34.2% (55/161) | 53.4% (101/189) | 38.0% (63/166) | 45.4% (93/205) | 45.8% (97/212) | 51.5% (103/200) | 37.1% (72/194) | 51.5% (102/198) |
| Adrenaline | 76.0% | 26.7% (4/15) | 52.9% (9/17) | 22.7% (5/22) | 50.0% (14/28) | 44.4% (12/27) | 41.7% (10/24) | 59.4% (19/32) | 26.9% (7/26) |
| Corrosive Wave | 13.0% | 35.3% (6/17) | 35.3% (6/17) | 46.7% (7/15) | 56.8% (25/44) | 57.6% (19/33) | 42.4% (14/33) | 37.5% (12/32) | 54.5% (18/33) |
| Envenom | 28.1% | 33.3% (8/24) | 39.1% (9/23) | 24.0% (6/25) | 37.5% (12/32) | 46.2% (12/26) | 38.7% (12/31) | 17.2% (5/29) | 60.0% (21/35) |
| Grand Finale | 3.7% | 30.4% (7/23) | 17.9% (5/28) | 32.1% (9/28) | 22.7% (10/44) | 22.0% (9/41) | 7.9% (3/38) | 37.1% (13/35) | 17.6% (6/34) |
| Master Planner | 15.2% | 33.3% (5/15) | 13.3% (2/15) | 36.8% (7/19) | 26.7% (8/30) | 33.3% (10/30) | 35.3% (12/34) | 21.7% (5/23) | 35.1% (13/37) |
| Prepared | 37.7% | 32.9% (166/505) | 55.7% (295/530) | 39.4% (209/530) | 55.6% (325/585) | 57.6% (337/585) | 58.4% (342/586) | 48.9% (296/605) | 56.2% (330/587) |
| Silent skip | — | 24.1% (1333/5537) | 6.0% (365/6113) | 23.0% (1335/5798) | 5.3% (364/6889) | 4.9% (336/6819) | 4.9% (337/6815) | 5.2% (356/6829) | 5.0% (340/6826) |

| Hero | Fixed menus | Bridge skip | Practice skip | Act 1 offer | Joint survivors | Bridge size | Practice size | Δ cards and 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 160 | 18.7% | 6.5% | 5 | 683 | 14.98 | 15.58 | +0.60 [+0.50, +0.70] |
| Ironclad | 160 | 18.7% | 6.5% | 8 | 178 | 17.68 | 18.60 | +0.92 [+0.66, +1.17] |
| Silent | 160 | 21.9% | 5.6% | 5 | 541 | 16.87 | 17.48 | +0.62 [+0.50, +0.73] |
| Silent | 160 | 21.9% | 5.6% | 8 | 76 | 19.68 | 20.93 | +1.25 [+0.82, +1.66] |

Skip probabilities refer to identical historical menus. Deck sizes condition on both policies reaching the same numbered Act 1 offer. The Joy-first agent skips less and carries more cards at comparable points in the run.

| Card | Arm | Picked | Drawn | Playable | First chance | Used | Trigger | Playable, unused | Reused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MASTER_PLANNER | control | 8 | 8 | 8 | 1 | 3 | 0 | 5 | 0 |
| MASTER_PLANNER | full | 12 | 12 | 12 | 1 | 4 | 1 | 8 | 0 |
| MASTER_PLANNER | local | 10 | 10 | 10 | 0 | 2 | 1 | 8 | 0 |
| CORROSIVE_WAVE | control | 25 | 24 | 24 | 1 | 17 | 0 | 7 | 3 |
| CORROSIVE_WAVE | full | 14 | 14 | 14 | 2 | 10 | 0 | 4 | 3 |
| CORROSIVE_WAVE | local | 19 | 19 | 19 | 0 | 13 | 0 | 6 | 5 |

The post-hoc timing study compares playing immediately with taking a different action once. It evaluates every legal action on six new streams at the first observed opportunity. It preserves relative probabilities within each group, then resumes the same policy. Differences use percentage points or 100 times the score.

| Card | Arm | Eligible | Valid starts | Branches | Δ clear | Δ fight score × 100 | Δ three clears | Δ discard → hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CORROSIVE_WAVE | control | 24 | 24 | 1152 | -4.86 [-13.21, +0.00] | +0.84 [-1.90, +5.10] | +1.27 [-3.56, +6.64] | +0.71 [-2.02, +4.14] |
| MASTER_PLANNER | control | 8 | 8 | 384 | +4.33 [-0.00, +12.98] | +0.88 [-2.76, +5.11] | -4.66 [-17.90, +8.74] | +0.33 [-5.06, +6.04] |
| CORROSIVE_WAVE | full | 14 | 14 | 540 | -7.20 [-22.58, +2.23] | +2.53 [-0.46, +6.12] | -7.02 [-16.35, +1.11] | +0.00 [-0.00, +0.00] |
| MASTER_PLANNER | full | 12 | 12 | 540 | +0.17 [-22.22, +19.97] | -4.60 [-10.36, +0.48] | -6.92 [-20.61, +6.25] | -0.53 [-9.91, +8.31] |
| CORROSIVE_WAVE | local | 19 | 19 | 918 | -1.75 [-5.26, +0.01] | -1.31 [-4.50, +1.74] | +1.93 [-3.65, +8.22] | -0.26 [-10.23, +8.36] |
| MASTER_PLANNER | local | 10 | 10 | 378 | +3.35 [-4.95, +15.00] | -4.86 [-15.41, +4.15] | -5.21 [-13.48, +2.79] | -6.13 [-10.91, -1.53] |

The following breakdown groups by the first graph support relation at pickup. It averages repeated appearances within an opening before bootstrapping. Selection and small samples limit inference.

| Card | Prior support | Valid rows | Openings | Δ clear | Δ fight score × 100 | Δ three clears | Δ discard → hit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CORROSIVE_WAVE | 0-1 | 47 | 36 | -6.50 [-14.80, -0.03] | +1.56 [-0.92, +4.42] | -2.06 [-6.82, +2.09] | +1.68 [-1.01, +5.02] |
| CORROSIVE_WAVE | 2+ | 10 | 8 | -1.04 [-3.12, +0.02] | -1.96 [-4.94, +0.73] | +6.91 [-1.63, +18.30] | -1.89 [-5.67, +0.02] |
| MASTER_PLANNER | 0-1 | 22 | 18 | +3.40 [-12.46, +16.59] | -3.88 [-8.63, +0.37] | -4.81 [-13.67, +3.79] | -0.94 [-4.60, +3.26] |
| MASTER_PLANNER | 2+ | 8 | 6 | +0.00 [-0.00, +0.00] | -0.08 [-5.75, +7.00] | -7.43 [-13.97, -0.50] | -9.65 [-22.86, +0.00] |

Across the three policies, only two of 30 eligible Master Planner records and three of 57 Corrosive Wave records play that card immediately. Forced early play does not consistently improve the next three fights. Only six unique Master Planner openings have at least two recorded support cards before pickup.

### Knowledge graph

Raw and graph-assisted rankings on fixed menus with different graph scores. The raw change compares against the 152-batch parent. Runtime reranking alone cannot demonstrate that the network has learned the graph.

| Hero | Arm | Raw | With graph | Top card changes | Raw Δ from parent (pp) |
| --- | --- | --- | --- | --- | --- |
| Ironclad | control | 49.8% | 93.8% | 43/80 | -1.04 [-6.46, +4.58] |
| Ironclad | full | 50.0% | 93.8% | 41/80 | -0.83 [-5.00, +2.92] |
| Ironclad | local | 49.8% | 93.8% | 39/80 | -1.04 [-6.67, +4.58] |
| Silent | control | 52.9% | 94.2% | 40/80 | -1.04 [-6.25, +4.58] |
| Silent | full | 52.9% | 93.8% | 43/80 | -1.04 [-5.21, +3.54] |
| Silent | local | 51.0% | 94.8% | 42/80 | -2.92 [-8.33, +2.71] |

| Card | Menus | Zero bias | Higher rival | Mass fell | Off | Own Δ | Rivals Δ | On | 4× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 243 | 81 | 65 | 52 | 36.5% | +33.34 | -18.76 | 51.1% | 51.1% |
| Juggling | 218 | 113 | 92 | 88 | 16.6% | +15.82 | -11.39 | 21.1% | 25.9% |
| Stoke | 55 | 38 | 35 | 35 | 29.1% | +6.97 | -16.58 | 19.4% | 17.3% |
| Thrash | 44 | 25 | 27 | 27 | 40.4% | +11.51 | -25.56 | 26.3% | 25.2% |
| Acrobatics | 200 | 83 | 37 | 31 | 34.1% | +28.14 | -11.99 | 50.3% | 53.2% |
| Adrenaline | 24 | 14 | 14 | 14 | 55.2% | +17.24 | -31.98 | 40.4% | 35.2% |
| Corrosive Wave | 33 | 12 | 7 | 6 | 28.4% | +32.32 | -16.09 | 44.7% | 50.7% |
| Envenom | 31 | 9 | 6 | 6 | 17.3% | +39.91 | -15.37 | 41.9% | 52.7% |
| Grand Finale | 38 | 16 | 24 | 24 | 30.1% | +8.48 | -20.04 | 18.5% | 18.3% |
| Master Planner | 34 | 12 | 14 | 11 | 15.9% | +29.60 | -20.23 | 25.2% | 32.8% |
| Prepared | 586 | 289 | 146 | 137 | 48.4% | +22.26 | -14.86 | 55.8% | 53.8% |

Take the first menu with at least 0.10 total variation from toggling the graph in 96 new openings per hero. Evaluate each legal action on two additional paired streams, then resume Late. Estimate effects under the three action distributions. All differences are multiplied by 100.

| Hero | Contrast | Menus | Branches | Top changes | TV | Next three | Mean J | Train return |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | boost-full | 90 | 722 | — | — | -0.80 [-2.24, +0.40] | -0.16 [-0.43, +0.08] | -0.09 [-0.27, +0.09] |
| Ironclad | full-off | 90 | 722 | 42 | 40.7% | +0.87 [-1.52, +3.24] | -0.18 [-0.80, +0.42] | -0.16 [-0.57, +0.24] |
| Silent | boost-full | 92 | 736 | — | — | +0.44 [-0.57, +1.82] | +0.20 [-0.07, +0.52] | +0.13 [-0.05, +0.33] |
| Silent | full-off | 92 | 736 | 55 | 45.6% | +0.42 [-2.47, +3.28] | +0.40 [-0.11, +0.92] | +0.24 [-0.10, +0.58] |

Use one stream to choose the highest-return action and the other to evaluate it, then swap. Compare against uniform sampling on the same legal menu. Prefer neither tied action. Gains are multiplied by 100.

| Hero | Return | Menus | In-sample gain | Held gain | Held Δ three | Top agreement | Chance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | mean | 90 | +3.07 [+2.67, +3.44] | +0.80 [+0.31, +1.29] | +2.22 [-2.08, +6.39] | 37.9% | 24.9% |
| Ironclad | late | 90 | +4.18 [+3.66, +4.70] | +0.98 [+0.34, +1.63] | +3.06 [-1.53, +7.64] | 31.8% | 24.9% |
| Silent | mean | 92 | +2.90 [+2.56, +3.22] | +0.34 [-0.10, +0.79] | -1.95 [-5.89, +2.26] | 34.8% | 25.0% |
| Silent | late | 92 | +3.88 [+3.44, +4.31] | +0.26 [-0.30, +0.82] | -2.49 [-6.70, +2.04] | 31.2% | 25.0% |

The graph moves enough probability to change the leading pick in 42 of 90 Ironclad and 55 of 92 Silent selected menus. Fourfold weight does not consistently improve held outcomes. With late weighting, only about 31–32% of the best actions match between two streams. The simulator is a noisy source of preference rankings.

### Repeated combat outcomes

The Ironclad path requires a burn followed by an extra draw and replay of the same previously used instance. The Silent path requires discard and automatic play of the same instance. A linked hit requires a witnessed path to effective direct damage in the same turn. Consecutive fights count once per run. The wider criterion requires both resource links and productive draws in each fight.

| Hero | Arm | Start turns | Subsequent hit | Matched play | Linked hit | Runs with linked hit |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 13674 | 4921 | 74 | 52 | 44 |
| Ironclad | local | 13904 | 5033 | 59 | 43 | 41 |
| Ironclad | full | 13579 | 4883 | 79 | 54 | 46 |
| Silent | control | 12529 | 8640 | 2032 | 1070 | 355 |
| Silent | local | 12299 | 8590 | 2204 | 1216 | 367 |
| Silent | full | 12495 | 8602 | 2141 | 1126 | 351 |

| Hero | Arm | Burn or discard in both | Hits via path in both | Also won both | Links and flow in both | Also won both |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 999 | 1 | 0 | 360 | 285 |
| Ironclad | local | 998 | 0 | 0 | 352 | 288 |
| Ironclad | full | 998 | 1 | 1 | 363 | 279 |
| Silent | control | 949 | 155 | 116 | 482 | 393 |
| Silent | local | 963 | 170 | 136 | 475 | 373 |
| Silent | full | 959 | 156 | 120 | 491 | 390 |

| Hero | Arm | J | L4 | Six fights or more | First 3 | Last 3 | Final loss lifts L4 | High J losses | High L4 losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 0.2368 | 0.2683 | 788 | 0.1462 | 0.3363 | 68.1% (681/1000) | 0 | 3 |
| Ironclad | local | 0.2362 | 0.2684 | 805 | 0.1461 | 0.3360 | 65.8% (658/1000) | 0 | 0 |
| Ironclad | full | 0.2400 | 0.2729 | 784 | 0.1477 | 0.3468 | 68.5% (685/1000) | 0 | 2 |
| Silent | control | 0.2759 | 0.3104 | 717 | 0.1718 | 0.4025 | 73.2% (732/1000) | 0 | 1 |
| Silent | local | 0.2750 | 0.3085 | 712 | 0.1700 | 0.3965 | 73.8% (738/1000) | 0 | 1 |
| Silent | full | 0.2785 | 0.3132 | 708 | 0.1751 | 0.4074 | 75.5% (755/1000) | 0 | 2 |

### Combat without search

The ranking diagnostics compare legal actions at matched Act 2 hands, each with four independent continuations under a frozen follow-up policy. A separate check repeats changed top actions on 16 fresh streams per action, clustered by opening. Combat-only restarts have no effect on full-run statistics.

| Split | Hero | Hands | Rankable | Eligible openings | Opposed | Search accuracy | Mean | Focus | Late | Late − Focus (pp) | Top changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | Ironclad | 383 | 167 | 105 | 269/1099 | 72.3% | 71.0% | 70.1% | 70.1% | +0.03 [-1.29, +1.49] | 57 |
| train | Silent | 382 | 160 | 102 | 216/1113 | 78.0% | 77.1% | 76.2% | 76.4% | +0.20 [-1.10, +1.48] | 66 |
| hold | Ironclad | 192 | 85 | 50 | 115/501 | 74.0% | 73.9% | 73.9% | 73.2% | -0.64 [-1.26, -0.16] | 23 |
| hold | Silent | 189 | 75 | 50 | 103/450 | 72.2% | 72.8% | 73.2% | 72.4% | -0.80 [-1.97, +0.08] | 23 |

| Hero | Metric | Openings | Search | Mean | Focus | Late | Late − Focus |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | loss | 50 | 1.6497 | 1.0363 | 1.0648 | 1.0868 | +0.0220 [-0.0051, +0.0525] |
| Ironclad | top_clear | 64 | 0.8971 | 0.8932 | 0.8932 | 0.8945 | +0.0013 [-0.0052, +0.0091] |
| Ironclad | expected_clear | 64 | 0.8970 | 0.8912 | 0.8914 | 0.8919 | +0.0005 [-0.0005, +0.0017] |
| Ironclad | expected_value | 64 | 0.7270 | 0.7213 | 0.7215 | 0.7218 | +0.0003 [-0.0006, +0.0013] |
| Silent | loss | 50 | 1.9252 | 1.0209 | 1.0400 | 1.0583 | +0.0183 [-0.0024, +0.0385] |
| Silent | top_clear | 64 | 0.7975 | 0.7956 | 0.7930 | 0.7943 | +0.0013 [-0.0039, +0.0078] |
| Silent | expected_clear | 64 | 0.7985 | 0.7884 | 0.7889 | 0.7884 | -0.0004 [-0.0013, +0.0005] |
| Silent | expected_value | 64 | 0.6605 | 0.6519 | 0.6524 | 0.6520 | -0.0004 [-0.0011, +0.0004] |

| Hero | Changes | Openings | Neither | Late only | Focus only | Both | Δ clear | Δ fight score on joint wins × 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 23 | 19 | 38 | 9 | 5 | 316 | +0.82 [-0.49, +1.97] | -0.62 [-3.27, +1.45] |
| Silent | 23 | 21 | 101 | 14 | 8 | 245 | +1.79 [-2.38, +6.85] | +0.37 [-1.71, +2.53] |

| Hero | Arm | Rollouts | First | Three | Reached boss | Act 2 clear | Finished suffix | Fight mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control_net | 256 | 255 | 113 | 12 | 5 | 0 | 0.343 |
| Ironclad | local_net | 256 | 256 | 112 | 8 | 1 | 0 | 0.352 |
| Ironclad | full_net | 256 | 256 | 116 | 17 | 5 | 0 | 0.350 |
| Ironclad | control | 256 | 256 | 223 | 54 | 7 | 0 | 0.408 |
| Ironclad | local | 256 | 256 | 226 | 50 | 12 | 0 | 0.415 |
| Ironclad | full | 256 | 256 | 220 | 58 | 13 | 0 | 0.405 |
| Ironclad | save_focus | 256 | 256 | 217 | 71 | 11 | 0 | 0.406 |
| Ironclad | saving | 256 | 256 | 219 | 69 | 20 | 0 | 0.401 |
| Silent | control_net | 256 | 246 | 74 | 5 | 0 | 0 | 0.400 |
| Silent | local_net | 256 | 241 | 78 | 3 | 0 | 0 | 0.405 |
| Silent | full_net | 256 | 246 | 71 | 3 | 0 | 0 | 0.400 |
| Silent | control | 256 | 256 | 174 | 21 | 2 | 0 | 0.446 |
| Silent | local | 256 | 255 | 179 | 24 | 7 | 0 | 0.445 |
| Silent | full | 256 | 256 | 178 | 26 | 8 | 0 | 0.442 |
| Silent | save_focus | 256 | 255 | 172 | 32 | 6 | 0 | 0.443 |
| Silent | saving | 256 | 255 | 171 | 31 | 7 | 0 | 0.438 |

| Hero | Contrast | Δ first three | Δ Act 2 |
| --- | --- | --- | --- |
| Ironclad | full_net-local_net | +1.56 [-3.52, +6.64] | +1.56 [+0.00, +3.91] |
| Ironclad | full-local | -2.34 [-6.25, +0.78] | +0.39 [-1.56, +2.34] |
| Ironclad | full-full_net | +40.62 [+32.81, +48.06] | +3.12 [+1.17, +5.47] |
| Ironclad | saving-save_focus | +0.78 [-1.95, +3.52] | +3.52 [+0.78, +6.64] |
| Silent | full_net-local_net | -2.73 [-7.42, +1.95] | +0.00 [+0.00, +0.00] |
| Silent | full-local | -0.39 [-4.30, +3.52] | +0.39 [-0.78, +1.56] |
| Silent | full-full_net | +41.80 [+33.20, +50.40] | +3.12 [+0.78, +6.25] |
| Silent | saving-save_focus | -0.39 [-3.91, +3.12] | +0.39 [-1.17, +1.95] |

| Arm | Hero | Fresh W | Resumed W | Won forks / attempts | Menus with win variation | Late draft W | Second combat slot W |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control | Ironclad | 0/144 | 8/240 | 12/2333 | 3/192 | 3/384 | 9/169 |
| control | Silent | 0/144 | 4/240 | 6/2291 | 2/192 | 0/384 | 6/129 |
| local | Ironclad | 0/144 | 6/240 | 13/2337 | 4/192 | 4/384 | 9/169 |
| local | Silent | 0/144 | 4/240 | 6/2292 | 2/192 | 0/384 | 6/129 |
| full | Ironclad | 0/144 | 7/240 | 11/2330 | 2/192 | 2/384 | 9/169 |
| full | Silent | 0/144 | 4/240 | 6/2292 | 2/192 | 0/384 | 6/129 |

Late increases average rule scores over Focus for both heroes. It clears Act 2 in 7 and 2 full-run evaluations per thousand, compared with 14 and 6 for Focus. Neither hero has a detectable improvement on repeated changed combat choices. Full victory remains unsolved.

## Reproduction

Run from `spirejoy/` in the prepared workspace. Public files contain code and aggregate results. A complete replication needs the local simulator, feature tables, archived self-play, self-trained parent checkpoints and held diagnostic panels. Training expects fresh output directories. The Apple Silicon offline package includes the frozen policies, simulator and instructions in START.md. It leaves the live advisor unchanged.

~~~sh
mkdir -p runs/g115
uv run --locked python g113_bank.py 6 train hold
uv run --locked python g113_repeat_pairs.py 6
uv run --locked python g114_bank.py 6
uv run --locked --with torch python g115_start.py 5
uv run --locked --with torch python g115_bridge.py 4
uv run --locked --with torch python g115_train.py control 3
uv run --locked --with torch python g115_train.py full 3
uv run --locked python g115_play.py test 6
uv run --locked python g115_eval.py 6
uv run --locked python g115_play.py hold 6
uv run --locked --with torch python g115_stages.py 6
uv run --locked --with torch python g115_proof.py
uv run --locked --with torch python g115_audit.py 4
uv run --locked --with torch python g115_transfer.py 5
uv run --locked python g115_panel.py
uv run --locked python g115_decisions.py 5
uv run --locked python g115_consistency.py
uv run --locked python g115_receipts.py 6 control local full
uv run --locked python g115_opportunities.py
uv run --locked python g115_activation.py 4
uv run --locked python g115_context.py
uv run --locked python g115_repeat.py 4
uv run --locked --with torch python g115_report.py
uv run --locked python g115_winlog.py
uv run --locked --with torch python g115_release.py
~~~
