# SpireJoy · Scratch 111

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. A directed knowledge graph changes how the policy ranks offered cards. A separate rule model evaluates observed battles at run end. Both heroes share weights. The project trains from random initialization without author policy weights, human gameplay decisions or player ratings.

The 128-batch staged policy cleared Act 1 on 127 of 1,000 Ironclad starts and 61 of 1,000 Silent starts. A matched pure-victory policy cleared 59 and 29. **No policy finished a full A10 run on this panel.** The result measures early progress. Joy wins per victory remain undefined. All checkpoints descend from our own random initialization. We kept the live advisor unchanged.

[Chinese report](spirejoy/GRAPH111.md) · [Protocol](spirejoy/GRAPH111_PLAN.md) · [Full runs](spirejoy/results/graph111.json) · [Training checks](spirejoy/results/graph111-training.json) · [Graph audit](spirejoy/results/graph111-audit.json)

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
              Assisted fight wins → teacher T=1.0 → full KL + play-only KL
              96 archived self-play updates per batch in the last 24 batches
              Local, Full and Blend reset two of eight starts per hero
              Earlier resets as training progresses
               [Act 3 draft]       [Act 3 combat]
                     ↓                    ↓
               All legal picks      All legal actions
               4 streams each       1 stream each
                      ╲                  ╱
                   Self-play to episode end
                              ↓
 INDEPENDENT    [Fight 1] ... [Fight N] → burst, links, flow, reuse
 RULE JOYRM     Control & Local     J = mean across fights
                Full (153–176)      K = top 4 clears per act, sum / 12
                              ↓
 TERMINAL       Steps 1–64          J / 2
 RETURN         Steps 65–152        (J + W) / 2
                Steps 153–176       (J + W) / 2 or (K + W) / 2
                Blend (153–176)     (W + .90 K + .10 J) / 2
                Evaluation          same J and W for every actor
~~~

The graph shifts the relative scores of offered cards through their unmet requirements and available suppliers. Reordering happens inside the take distribution. The network chooses the total probability of taking a card. Turning up the graph gain leaves that total unchanged on the same menu. The card temperature at evaluation is 0.35. A graph built for v0.115.0 is mapped to a v0.111.0 simulator. Unmapped relations contribute no bias.

## Training and credit

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:152}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g111_train.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL.

The [initialization audit](spirejoy/results/graph103-origin.json) recreates 47 tensors. The [first stage](spirejoy/results/graph111-stages.json) removes the run win flag before computing policy advantages. Search can still assess local fight outcomes. The 128-batch pure win and staged references have the same batch count. The pure win policy had too little signal for a main optimizer step in its first 64 batches. The staged policy took 128 steps in that period. The comparison includes this difference in update frequency.

| Policy | Training batches | Signal or intervention |
| --- | --- | --- |
| win64, binary | 64, 128 | Full victory only |
| joy64, practice | 64, 128 | Joy only for 64 batches, then the mixed return |
| parent | 152 | Joint PPO and combat distillation |
| control | 176 | Historical restart points |
| local | 176 | Prioritize recoverable Act 3 states |
| full | 176 | Same starts and terminal credit for each act |

### What changes at the final 24 batches

Control and Local retain $(J+W)/2$. Full replaces $J$ for training only with [an act-level score](spirejoy/joyrm/earned111.py). Within each act, order the scores of cleared battles from largest to smallest and fill missing entries with zeros. The sum of the first four scores per act is divided by twelve. Evaluation always uses the full-run mean $J$.

$$
K=\frac{1}{12}\sum_{a=1}^3 \sum_{i=1}^4 q^{\mathrm{clear}}_{a,(i)}
\qquad R_{\mathrm{Full}}=(K+W)/2
$$

Local and Full share the same training schedule and random streams. Two of eight paired starts per hero and batch change relative to Control. The two new slots start at a late reward and a combat menu in Act 3. Depth moves back through the sequence as training advances. The policy takes over at the decision. Candidate trajectories came from self-play on training openings only. Searching 28 late positions recovered three paths that reached the end. No stored winning choice is supplied as an action label. Actual rollout length and menu width vary.

| Arm | Hero | Fresh W | Resumed W | Won forks / attempts | Menus with win variation | Late draft W | Second combat slot W |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control | Ironclad | 0/144 | 0/240 | 4/2377 | 2/192 | 4/384 | 0/212 |
| control | Silent | 0/144 | 0/240 | 0/2388 | 0/192 | 0/384 | 0/225 |
| local | Ironclad | 0/144 | 7/240 | 14/2342 | 3/192 | 2/384 | 12/169 |
| local | Silent | 0/144 | 4/240 | 6/2291 | 2/192 | 0/384 | 6/129 |
| full | Ironclad | 0/144 | 9/240 | 14/2337 | 3/192 | 2/384 | 12/169 |
| full | Silent | 0/144 | 4/240 | 6/2290 | 2/192 | 0/384 | 6/129 |

Resumed training games are highly selected and can overlap with the forks. They do not enter the evaluation.

## Paired A10 evaluation

Each setting plays the same 1,000 fresh openings per hero. The intervals reflect differences across paired openings, with one training initialization. A joy win requires victory and $J\ge0.70$. A dash denotes an undefined conditional ratio. There is no human satisfaction measurement. Exit size includes deaths.

The primary contrast holds the training starts fixed. Replacing the mean battle score with the act score moved Silent Act 1 clears from 89 to 114, a gain of 2.5 percentage points (paired 95% interval +0.3 to +4.8). Mean evaluation joy fell by 0.00685 (−0.01234 to −0.00143). Ironclad gained six Act 1 clears but lost one Act 2 clear. The shared parent still had 13 Ironclad Act 2 clears compared with three for Full. Across 15 primary settings, two early checkpoints and one exploratory refit, 36,000 attempts reuse the same 2,000 openings. They cannot be counted as independent games.

| Hero | Contrast | Win-only J | Staged J | Win-only Act 1 | Staged Act 1 | Δ Act 1 | Δ Act 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | joy64 − win64 | 0.1818 | 0.2017 | 63 | 90 | +2.70 [+0.80, +4.80] | +0.20 [+0.00, +0.50] |
| Ironclad | practice − binary | 0.1820 | 0.2225 | 59 | 127 | +6.80 [+4.40, +9.20] | +0.20 [+0.00, +0.50] |
| Silent | joy64 − win64 | 0.2080 | 0.2382 | 31 | 38 | +0.70 [-0.70, +2.20] | +0.00 [+0.00, +0.00] |
| Silent | practice − binary | 0.2086 | 0.2749 | 29 | 61 | +3.20 [+1.50, +4.90] | +0.00 [+0.00, +0.00] |

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 59 | 0 | 0 | 0.0% | 0.0% | — | 0.1820 | 16.6 | 0 |
| binary | Silent | 29 | 0 | 0 | 0.0% | 0.0% | — | 0.2086 | 18.0 | 0 |
| practice | Ironclad | 127 | 2 | 0 | 0.0% | 0.0% | — | 0.2225 | 18.7 | 0 |
| practice | Silent | 61 | 0 | 0 | 0.0% | 0.0% | — | 0.2749 | 19.7 | 0 |
| parent | Ironclad | 212 | 13 | 0 | 0.0% | 0.0% | — | 0.2359 | 19.8 | 0 |
| parent | Silent | 97 | 1 | 0 | 0.0% | 0.0% | — | 0.2851 | 20.5 | 0 |
| control | Ironclad | 194 | 5 | 0 | 0.0% | 0.0% | — | 0.2392 | 19.9 | 0 |
| control | Silent | 86 | 0 | 0 | 0.0% | 0.0% | — | 0.2908 | 20.4 | 0 |
| local | Ironclad | 181 | 4 | 0 | 0.0% | 0.0% | — | 0.2299 | 19.4 | 0 |
| local | Silent | 89 | 0 | 0 | 0.0% | 0.0% | — | 0.2812 | 20.2 | 0 |
| full | Ironclad | 187 | 3 | 0 | 0.0% | 0.0% | — | 0.2270 | 19.5 | 0 |
| full | Silent | 114 | 1 | 0 | 0.0% | 0.0% | — | 0.2744 | 20.4 | 0 |
| parent_net | Ironclad | 25 | 0 | 0 | 0.0% | 0.0% | — | 0.1749 | 16.8 | 0 |
| parent_net | Silent | 11 | 0 | 0 | 0.0% | 0.0% | — | 0.2240 | 18.3 | 0 |
| control_net | Ironclad | 28 | 0 | 0 | 0.0% | 0.0% | — | 0.1840 | 17.1 | 0 |
| control_net | Silent | 5 | 0 | 0 | 0.0% | 0.0% | — | 0.2331 | 18.4 | 0 |
| local_net | Ironclad | 19 | 0 | 0 | 0.0% | 0.0% | — | 0.1787 | 16.9 | 0 |
| local_net | Silent | 5 | 0 | 0 | 0.0% | 0.0% | — | 0.2251 | 18.3 | 0 |
| full_net | Ironclad | 24 | 0 | 0 | 0.0% | 0.0% | — | 0.1749 | 16.8 | 0 |
| full_net | Silent | 6 | 0 | 0 | 0.0% | 0.0% | — | 0.2189 | 18.3 | 0 |
| off | Ironclad | 184 | 3 | 0 | 0.0% | 0.0% | — | 0.2249 | 19.4 | 0 |
| off | Silent | 99 | 0 | 0 | 0.0% | 0.0% | — | 0.2670 | 20.3 | 0 |
| boost | Ironclad | 183 | 2 | 0 | 0.0% | 0.0% | — | 0.2244 | 19.4 | 0 |
| boost | Silent | 126 | 1 | 0 | 0.0% | 0.0% | — | 0.2753 | 20.5 | 0 |
| stock | Ironclad | 233 | 11 | 0 | 0.0% | 0.0% | — | 0.2477 | 20.6 | 1 |
| stock | Silent | 119 | 3 | 0 | 0.0% | 0.0% | — | 0.2990 | 20.7 | 0 |
| extra | Ironclad | 237 | 10 | 0 | 0.0% | 0.0% | — | 0.2370 | 20.2 | 1 |
| extra | Silent | 121 | 2 | 0 | 0.0% | 0.0% | — | 0.2871 | 20.6 | 0 |
| saving | Ironclad | 223 | 12 | 0 | 0.0% | 0.0% | — | 0.2299 | 19.9 | 0 |
| saving | Silent | 126 | 0 | 0 | 0.0% | 0.0% | — | 0.2834 | 20.7 | 0 |

The suffix _net disables combat search. Off and boost disable or quadruple the graph on Full. Stock, extra and saving apply a lower combat temperature and a higher potion cost in search to Control, Local and Full respectively.

| Difference | Hero | Act 1 | Act 2 |
| --- | --- | --- | --- |
| practice-binary | Ironclad | +6.80 [+4.40, +9.20] | +0.20 [+0.00, +0.50] |
| practice-binary | Silent | +3.20 [+1.50, +4.90] | +0.00 [+0.00, +0.00] |
| control-parent | Ironclad | -1.80 [-4.60, +1.00] | -0.80 [-1.60, +0.00] |
| control-parent | Silent | -1.10 [-3.30, +1.10] | -0.10 [-0.30, +0.00] |
| full-parent | Ironclad | -2.50 [-5.20, +0.20] | -1.00 [-1.80, -0.30] |
| full-parent | Silent | +1.70 [-0.70, +4.20] | +0.00 [-0.30, +0.30] |
| local-control | Ironclad | -1.30 [-3.90, +1.30] | -0.10 [-0.70, +0.50] |
| local-control | Silent | +0.30 [-1.90, +2.50] | +0.00 [+0.00, +0.00] |
| full-local | Ironclad | +0.60 [-2.00, +3.20] | -0.10 [-0.60, +0.40] |
| full-local | Silent | +2.50 [+0.30, +4.80] | +0.10 [+0.00, +0.30] |
| full-control | Ironclad | -0.70 [-3.50, +2.20] | -0.20 [-0.80, +0.30] |
| full-control | Silent | +2.80 [+0.60, +5.00] | +0.10 [+0.00, +0.30] |
| full-off | Ironclad | +0.30 [-2.10, +2.80] | +0.00 [-0.40, +0.40] |
| full-off | Silent | +1.50 [-0.50, +3.50] | +0.10 [+0.00, +0.30] |
| boost-full | Ironclad | -0.40 [-2.30, +1.50] | -0.10 [-0.50, +0.30] |
| boost-full | Silent | +1.20 [-0.40, +2.80] | +0.00 [-0.30, +0.30] |
| full-full_net | Ironclad | +16.30 [+13.80, +18.70] | +0.30 [+0.00, +0.70] |
| full-full_net | Silent | +10.80 [+8.90, +12.80] | +0.10 [+0.00, +0.30] |
| full_net-local_net | Ironclad | +0.50 [-0.70, +1.70] | +0.00 [+0.00, +0.00] |
| full_net-local_net | Silent | +0.10 [-0.50, +0.70] | +0.00 [+0.00, +0.00] |
| saving-full | Ironclad | +3.60 [+0.60, +6.60] | +0.90 [+0.20, +1.70] |
| saving-full | Silent | +1.20 [-1.40, +3.70] | -0.10 [-0.30, +0.00] |
| saving-extra | Ironclad | -1.40 [-4.00, +1.30] | +0.20 [-0.70, +1.10] |
| saving-extra | Silent | +0.50 [-2.10, +2.90] | -0.20 [-0.50, +0.00] |

### When the policy takes over

| Hero | Actor | Train draft W | Train fight W | Held fight clear | Held run W | Comparable openings | Mean reversals | Top 4 reversals | Top 4 ties | Soft ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent | 0/16 | 7/16 | 75/88 | 0/88 | 4 | 31.2% | 0.0% | 0.0% | 0.0% |
| Ironclad | control | 0/16 | 7/16 | 78/88 | 0/88 | 3 | 10.7% | 0.0% | 0.0% | 0.0% |
| Ironclad | local | 1/16 | 7/16 | 77/88 | 0/88 | 4 | 25.5% | 0.0% | 0.0% | 0.0% |
| Ironclad | full | 2/16 | 6/16 | 75/88 | 0/88 | 4 | 44.8% | 0.0% | 0.0% | 0.0% |
| Silent | parent | 0/8 | 1/8 | 79/96 | 0/96 | 6 | 29.3% | 0.0% | 11.1% | 0.0% |
| Silent | control | 0/8 | 1/8 | 80/96 | 0/96 | 6 | 31.8% | 0.0% | 11.9% | 0.0% |
| Silent | local | 0/8 | 0/8 | 77/96 | 0/96 | 5 | 23.3% | 0.0% | 6.7% | 0.0% |
| Silent | full | 0/8 | 1/8 | 81/96 | 0/96 | 5 | 22.9% | 0.0% | 6.7% | 0.0% |

Training diagnostics replay the three successful games at the last reward or the start of the final fight, eight streams per opening. Held continuations start one eligible encounter earlier than the deepest one on separate openings. A reversal means that a failed fight earned a higher terminal return than a cleared fight at the same decision point. Pairwise estimates weight comparable openings equally. A separate offline calculation discounts each successive rank within an act by 0.75. The policies did not train on that alternative.

| Hero | Actor | Fights | Zero gain / clears | Mean K | Boss fights >8 turns | Score rose after 8 | Long boss clears |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | control | 8546 | 4.8% (362/7546) | 0.1170 | 306 | 138 | 116 |
| Ironclad | local | 8360 | 4.6% (341/7361) | 0.1101 | 279 | 114 | 116 |
| Ironclad | full | 8474 | 5.2% (387/7475) | 0.1100 | 300 | 112 | 108 |
| Silent | control | 7282 | 2.9% (181/6282) | 0.1192 | 246 | 122 | 67 |
| Silent | local | 7242 | 3.2% (198/6242) | 0.1160 | 247 | 115 | 69 |
| Silent | full | 7408 | 2.9% (189/6408) | 0.1176 | 259 | 140 | 90 |

Zero gain counts a clear that leaves the running sum of the four highest scores unchanged. The late boss columns compare the complete record with the same fight truncated at eight turns.

## Offer-conditioned choices

The [community reference](spirejoy/V8_FORK_RESULTS.md) aggregates 30,624 Ironclad and 25,772 Silent games on v0.111.0. Model fractions are picks per offer. Different routes and survival change which offers appear. Community data only enter the report.

| Card | Community | binary | practice | parent | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 34.7% (70/202) | 52.5% (114/217) | 49.0% (118/241) | 61.7% (148/240) | 54.0% (129/239) | 45.5% (112/246) | 32.9% (76/231) | 45.6% (108/237) |
| Juggling | 11.1% | 18.7% (35/187) | 20.7% (43/208) | 21.6% (47/218) | 19.8% (45/227) | 18.6% (40/215) | 18.5% (40/216) | 15.8% (35/222) | 19.8% (43/217) |
| Stoke | 49.7% | 20.0% (4/20) | 32.1% (9/28) | 21.7% (10/46) | 27.8% (15/54) | 15.4% (8/52) | 22.2% (12/54) | 27.3% (12/44) | 26.9% (14/52) |
| Thrash | 39.7% | 10.5% (2/19) | 31.2% (15/48) | 19.6% (9/46) | 24.4% (10/41) | 22.9% (11/48) | 17.0% (8/47) | 44.4% (20/45) | 14.0% (6/43) |
| Ironclad skip | — | 24.1% (1495/6192) | 8.3% (609/7323) | 6.7% (551/8254) | 3.5% (283/8062) | 6.0% (469/7828) | 6.8% (541/7949) | 7.2% (569/7893) | 6.8% (535/7895) |
| Acrobatics | 45.0% | 35.1% (61/174) | 55.9% (104/186) | 51.4% (108/210) | 56.9% (124/218) | 54.6% (112/205) | 49.3% (105/213) | 32.0% (63/197) | 48.1% (104/216) |
| Adrenaline | 76.0% | 25.0% (3/12) | 58.8% (10/17) | 45.5% (15/33) | 56.5% (13/23) | 34.6% (9/26) | 36.4% (8/22) | 32.0% (8/25) | 46.4% (13/28) |
| Corrosive Wave | 13.0% | 35.3% (6/17) | 60.0% (15/25) | 55.0% (11/20) | 53.8% (14/26) | 65.5% (19/29) | 48.4% (15/31) | 33.3% (11/33) | 60.7% (17/28) |
| Envenom | 28.1% | 50.0% (7/14) | 56.5% (13/23) | 46.7% (14/30) | 61.3% (19/31) | 50.0% (14/28) | 63.3% (19/30) | 41.4% (12/29) | 57.1% (16/28) |
| Grand Finale | 3.7% | 29.4% (5/17) | 17.6% (3/17) | 24.0% (6/25) | 13.0% (3/23) | 27.3% (6/22) | 17.4% (4/23) | 21.7% (5/23) | 25.0% (8/32) |
| Master Planner | 15.2% | 25.0% (4/16) | 28.6% (6/21) | 14.3% (4/28) | 27.3% (6/22) | 34.4% (11/32) | 28.1% (9/32) | 21.4% (6/28) | 35.1% (13/37) |
| Prepared | 37.7% | 35.9% (185/515) | 57.9% (305/527) | 59.2% (353/596) | 64.3% (377/586) | 61.3% (357/582) | 53.3% (321/602) | 45.4% (273/601) | 52.2% (325/623) |
| Silent skip | — | 24.7% (1375/5559) | 5.7% (351/6132) | 4.7% (319/6780) | 3.7% (248/6692) | 5.1% (339/6657) | 6.6% (451/6852) | 6.5% (439/6722) | 6.5% (450/6959) |

### Graph effect at fixed menus

Holding Full's menus fixed separates the focal card's contribution and the competing cards' contribution to its probability. Changes use percentage points, averaged over both insertion orders. Movement in probabilities gives no direct evidence about what the unaided network learned.

| Card | Menus | Zero bias | Higher rival | Mass fell | Off | Own Δ | Rivals Δ | On | 4× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 246 | 92 | 67 | 57 | 32.3% | +31.63 | -16.53 | 47.4% | 48.0% |
| Juggling | 216 | 113 | 101 | 99 | 17.6% | +14.23 | -11.91 | 19.9% | 23.9% |
| Stoke | 54 | 36 | 35 | 34 | 24.8% | +11.31 | -17.12 | 19.0% | 19.5% |
| Thrash | 47 | 33 | 32 | 32 | 36.5% | +5.52 | -24.84 | 17.2% | 15.6% |
| Acrobatics | 213 | 92 | 52 | 48 | 29.6% | +27.85 | -12.22 | 45.2% | 47.4% |
| Adrenaline | 22 | 12 | 12 | 12 | 45.9% | +17.07 | -23.79 | 39.2% | 29.6% |
| Corrosive Wave | 31 | 10 | 7 | 7 | 28.1% | +35.67 | -21.33 | 42.5% | 46.2% |
| Envenom | 30 | 4 | 4 | 4 | 21.4% | +48.75 | -15.12 | 55.0% | 61.4% |
| Grand Finale | 23 | 8 | 11 | 10 | 28.2% | +11.13 | -17.04 | 22.3% | 26.2% |
| Master Planner | 32 | 16 | 14 | 14 | 20.4% | +20.78 | -17.22 | 24.0% | 26.1% |
| Prepared | 602 | 296 | 155 | 142 | 42.6% | +23.38 | -14.35 | 51.6% | 50.7% |

On 80 menus per hero where the graph separates the options, Full changed the top card in 44 Ironclad and 43 Silent cases. Unaided pairwise agreement with the graph moved from 50.8% to 49.2% and from 54.0% to 51.0%. The assisted rates were 96.5% and 94.2%. This shows inference dependence. It does not establish learning of the relationships.

The [coverage check](spirejoy/results/graph111-coverage.json) found 14 of 32 Master Planner offers where the only available link came from a starter, excluded by the compiler. Restoring all mapped starter sources offline at one quarter of their unmet demand changed 727 of 6,852 Silent menu leaders and moved that card's mean probability from 24.0% to 27.1%. At full strength the figures were 1,297 and 42.7%. This did not change the tested policies. A larger global gain can also strengthen competitors. On 47 Thrash offers its own graph contribution was +5.52 points and competitors contributed −24.84 points.

### Exploratory refit

Blend is a separate 24-batch fit from the same parent, using the same menu assignment as Local and Full. The training return is $(W+0.9K+0.1J)/2$. We chose the mixture after examining the primary results. Its 2,000 starts match the other policies. This is an exploratory comparison on a reused evaluation panel. Flat menus have the same return across every legal option and all four paired streams, within a tolerance of $10^{-7}$.

| Hero | Policy | Flat menus / 120 | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Raw order | Graph on |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | local | 0 | 181 | 4 | 0 | 0.0% | 0.0% | — | 0.2299 | 52.5% | 91.9% |
| Ironclad | full | 4 | 187 | 3 | 0 | 0.0% | 0.0% | — | 0.2270 | 49.2% | 96.5% |
| Ironclad | blend | 0 | 206 | 10 | 0 | 0.0% | 0.0% | — | 0.2287 | 54.6% | 96.0% |
| Silent | local | 0 | 89 | 0 | 0 | 0.0% | 0.0% | — | 0.2812 | 57.5% | 93.1% |
| Silent | full | 13 | 114 | 1 | 0 | 0.0% | 0.0% | — | 0.2744 | 51.0% | 94.2% |
| Silent | blend | 0 | 114 | 2 | 0 | 0.0% | 0.0% | — | 0.2758 | 55.8% | 94.2% |

| Card | Community | binary | local | full | blend |
| --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 34.7% (70/202) | 54.0% (129/239) | 45.5% (112/246) | 42.7% (103/241) |
| Juggling | 11.1% | 18.7% (35/187) | 18.6% (40/215) | 18.5% (40/216) | 22.7% (59/260) |
| Stoke | 49.7% | 20.0% (4/20) | 15.4% (8/52) | 22.2% (12/54) | 34.8% (16/46) |
| Thrash | 39.7% | 10.5% (2/19) | 22.9% (11/48) | 17.0% (8/47) | 20.0% (10/50) |
| Ironclad skip | — | 24.1% (1495/6192) | 6.0% (469/7828) | 6.8% (541/7949) | 5.4% (440/8150) |
| Acrobatics | 45.0% | 35.1% (61/174) | 54.6% (112/205) | 49.3% (105/213) | 50.7% (108/213) |
| Adrenaline | 76.0% | 25.0% (3/12) | 34.6% (9/26) | 36.4% (8/22) | 35.5% (11/31) |
| Corrosive Wave | 13.0% | 35.3% (6/17) | 65.5% (19/29) | 48.4% (15/31) | 48.5% (16/33) |
| Envenom | 28.1% | 50.0% (7/14) | 50.0% (14/28) | 63.3% (19/30) | 41.4% (12/29) |
| Grand Finale | 3.7% | 29.4% (5/17) | 27.3% (6/22) | 17.4% (4/23) | 12.5% (4/32) |
| Master Planner | 15.2% | 25.0% (4/16) | 34.4% (11/32) | 28.1% (9/32) | 25.0% (7/28) |
| Prepared | 37.7% | 35.9% (185/515) | 61.3% (357/582) | 53.3% (321/602) | 53.2% (319/600) |
| Silent skip | — | 24.7% (1375/5559) | 5.1% (339/6657) | 6.6% (451/6852) | 5.2% (357/6819) |

[Refit audit and paired differences](spirejoy/results/graph111-rescue.json) · [Offline mixture check](spirejoy/results/graph111-blend.json)

Adding a small contribution from failed battles restored score variation. With Full, all options and streams tied on 17 of 240 draft menus. Every continuation on those menus failed to clear another encounter. Blend had zero such ties, but just five of its 384 branch points had any variation in full-game victory rate. Only 12 of the 320 runs that cleared Act 1 went on to clear Act 2. The shared parent still outperformed Blend on Ironclad Act 2 clears (13 versus 10).

After acquisition, 5 of 7 Master Planner runs and 14 of 16 Corrosive Wave runs recorded a play of the corresponding card. Three of the latter reused the same instance in a fight. These are small observational samples. Across the two fixed panels the unaided agreement changes relative to the parent had confidence intervals spanning zero. We did not fit a separate graph-free training control here.

## Reproduction

Run from `spirejoy/` in the prepared workspace. Public files contain code and aggregate results. A complete replication needs the local simulator, feature tables, archived self-play, self-trained parent checkpoints and held diagnostic panels. Training expects fresh output directories. The Apple Silicon offline package includes the frozen policies, simulator and instructions in START.md. It leaves the live advisor unchanged.

The Control checkpoint and logs are reused intact. The configuration hashes depend on the source files and manifests. Checkpoints are never installed into the running game.

~~~sh
mkdir -p runs/g111
uv run --locked python g111_bank.py 10
uv run --locked python g111_witness.py
for arm in local full
do
  uv run --locked --with torch python g111_train.py "$arm" 5
done
uv run --locked --with torch python g111_proof.py
uv run --locked --with torch python g111_audit.py 3
uv run --locked python g111_hold.py 3
uv run --locked python g111_handoff.py 2
uv run --locked python g111_blend.py
uv run --locked --with torch python g111_rescue.py train 7
uv run --locked --with torch python g111_rescue.py verify
uv run --locked python g111_eval.py 5 binary practice parent control control_net parent_net stock
uv run --locked python g111_eval.py 5 local local_net extra full full_net off boost saving
uv run --locked --with torch python g111_stages.py 6
for arm in control local full
do
  uv run --locked python g111_receipts.py "$arm" 4
done
uv run --locked python g111_mixeval.py 10
uv run --locked --with torch python g111_mixeval.py report
uv run --locked python g111_graph.py
uv run --locked python g111_coverage.py
uv run --locked python g111_repeat.py 5
uv run --locked --with torch python g111_report.py
uv run --locked --with torch python g111_release.py
~~~
