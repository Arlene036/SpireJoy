# SpireJoy · Scratch 120

SpireJoy is an experimental A10 policy for Ironclad and Silent. Both roles share a Transformer with separate build and combat blocks. Policy and navigation weights descend from a [verified random initialization](spirejoy/results/graph103-origin.json). No pretrained policy weights or human decisions are used.

**Research checkpoint only.** The joint update reached Act 3 in 14 of 1,000 Ironclad starts and none of 1,000 Silent starts. The parent reached Act 3 in 15 and 4 starts. Neither actor completed a run. The live advisor remains unchanged.

[Technical report](spirejoy/GRAPH120.md) · [Protocol](spirejoy/GRAPH120_PLAN.md) · [Training](spirejoy/results/graph120-training.json) · [Paired results](spirejoy/results/graph120.json) · [Same-offer interventions](spirejoy/results/graph120-intervention.json) · [Card picks](spirejoy/results/graph120-choices.json)

## Architecture

Each decision uses the current game state. The policy has two layers of self-attention. Each block projects Q, K and V from the same normalized tokens. The knowledge graph redistributes the probability of taking a card among offered cards. It leaves skip probability unchanged at a fixed menu. Graph v0.115.0 is mapped to the v0.111.0 simulator, with no extra bias for unavailable matches.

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
              │            softmax(T=.35)       softmax(T=.30)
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

 UPDATE       Select an eligible Act 2 boss, elite or later normal fight
              [Last preceding reward]      [One combat decision]
                    │
              [Option 1]  [Option 2]  ...  [Option n]
                    │          │                 │
              1 replay check + 3 new continuations per legal option
              The same parent policy acts after each intervention
                    │
              Delayed labels from JoyRM and battle / run outcomes
                    │
              Paired returns → reduce noisy differences → target q
                    │
              KL(q ‖ π) on the private block, norm and action head
              Build and Combat use separate optimizers
              Freeze the shared encoder, navigation and graph
~~~

## Training

[JoyRM](spirejoy/joyrm/settled30.py) is a separate rule-based scorer. After a run, it measures effective peak output $B$, resource links $L$, productive extra draws $F$ and reuse $E$ from battle events. Defeats also receive a score.

$$
J_b=0.35B_b+0.30L_b+0.20F_b+0.15E_b,\quad J=\frac{\sum_b J_b}{\max(1,N)}
$$

$W$ marks a full win. The two stages use $J/2$ for 64 batches and $(W+J)/2$ through batch 152. A [matched-start audit](spirejoy/results/graph115-start.json) found no wins in the first 64 batches. Switching the win term on earlier therefore produced identical updates on those samples. Later joint PPO uses $R=(W+0.90K+0.10J)/2$. $K$ sums the best four scores from cleared fights per act and divides by twelve. Remaining HP, deck length, skipping, specific cards and graph agreement have no direct bonus.

The parent has 200 self-play batches. For the private-layer update, select a reached Act 2 boss, elite or later normal fight. Sample a combat menu and the preceding card offer where available. Replay every legal option once for continuity and three more times to estimate its value. Give 50% weight to the immediate cleared-fight score, 25% to the next-three average including that fight, and 25% to terminal return. A cleared fight earns $(1+J_b)/2$ and a defeat earns zero in the local terms.

Center each action against the same menu within each stream. Reduce the absolute mean difference by half its paired standard error, flooring at zero. Recenter and divide by the square root of the mean within-menu variance, then clip to $[-2,2]$ to obtain $t$. With $p$ the original distribution including search or graph bias, train with

$$
q_a=0.2p_a+0.8\frac{p_a\exp(t_a)}{\sum_c p_c\exp(t_c)},\qquad
L=\mathbb E_s D_{\mathrm{KL}}(q_s\parallel\pi_\theta(\cdot\mid s)).
$$

Each tower has 144 Adam steps on 16 menus per hero per step. Shared, graph and navigation parameters stay fixed. Joint and isolated private tensors match exactly. An exploratory combat variant called tail transfers 25% of the target mass to actions outperforming the old distribution by more than 0.05 on all three streams. This affected only 20 of 422 combat menus. The same build weights are used for joint and tail.

## Paired A10 results

Each configuration uses the same 1,000 openings per hero. Binary receives win-only returns, practice follows the two-stage schedule and bridge starts with win-only returns before switching to mixed returns. These controls have 128 batches. Compare incremental updates to parent. Off and boost change the graph multiplier from 1 to 0 or 4. Raw disables combat search. Exit deck size includes losses. A rule-qualified win requires a full victory and $J\ge 0.70$. The fraction among wins is undefined with zero wins. No human enjoyment rate is inferred.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 77 | 3 | 0 | 0.0% | 0.0% | — | 0.1929 | 17.0 | 0 |
| binary | Silent | 57 | 0 | 0 | 0.0% | 0.0% | — | 0.2174 | 18.4 | 0 |
| practice | Ironclad | 190 | 8 | 0 | 0.0% | 0.0% | — | 0.2355 | 19.3 | 0 |
| practice | Silent | 71 | 0 | 0 | 0.0% | 0.0% | — | 0.2761 | 20.1 | 0 |
| bridge | Ironclad | 100 | 9 | 0 | 0.0% | 0.0% | — | 0.2031 | 17.6 | 0 |
| bridge | Silent | 50 | 0 | 0 | 0.0% | 0.0% | — | 0.2336 | 18.7 | 0 |
| parent | Ironclad | 245 | 15 | 0 | 0.0% | 0.0% | — | 0.2363 | 20.4 | 0 |
| parent | Silent | 148 | 4 | 0 | 0.0% | 0.0% | — | 0.2797 | 20.9 | 0 |
| build_only | Ironclad | 257 | 12 | 0 | 0.0% | 0.0% | — | 0.2394 | 20.4 | 0 |
| build_only | Silent | 144 | 1 | 0 | 0.0% | 0.0% | — | 0.2810 | 20.8 | 0 |
| combat_only | Ironclad | 242 | 15 | 0 | 0.0% | 0.0% | — | 0.2356 | 20.5 | 0 |
| combat_only | Silent | 148 | 0 | 0 | 0.0% | 0.0% | — | 0.2805 | 20.8 | 0 |
| joint | Ironclad | 260 | 14 | 0 | 0.0% | 0.0% | — | 0.2395 | 20.5 | 0 |
| joint | Silent | 150 | 0 | 0 | 0.0% | 0.0% | — | 0.2814 | 20.8 | 0 |
| tail | Ironclad | 264 | 13 | 0 | 0.0% | 0.0% | — | 0.2422 | 20.6 | 0 |
| tail | Silent | 149 | 1 | 0 | 0.0% | 0.0% | — | 0.2789 | 20.7 | 0 |
| off | Ironclad | 241 | 12 | 0 | 0.0% | 0.0% | — | 0.2378 | 20.3 | 0 |
| off | Silent | 152 | 0 | 0 | 0.0% | 0.0% | — | 0.2777 | 20.8 | 0 |
| boost | Ironclad | 246 | 14 | 0 | 0.0% | 0.0% | — | 0.2361 | 20.4 | 0 |
| boost | Silent | 152 | 1 | 0 | 0.0% | 0.0% | — | 0.2788 | 20.9 | 0 |
| raw | Ironclad | 72 | 1 | 0 | 0.0% | 0.0% | — | 0.1948 | 17.8 | 0 |
| raw | Silent | 23 | 1 | 0 | 0.0% | 0.0% | — | 0.2418 | 18.9 | 0 |

## One draft choice crossed with subsequent combat

Each comparison fixes the prefix and all later build weights. Enumerate every legal offer with both combat actors. Weight outcomes by the old or updated draft policy. All includes route changes. Matched requires the same act, floor, room type and encounter identity on every scored branch. Deltas are percentage points with 95% paired bootstrap intervals by opening. The last column selects by clear rate on two streams and tests the choice on the third. These selected starts do not estimate full-run win rates.

| Hero | Set | Menus | Parent clear | Draft Δ | Combat Δ | Both Δ | Interaction | Two-stream choice on third |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | all | 67 | 34.9% | +0.01 [-0.55, +0.52] | -0.57 [-1.59, +0.12] | -0.60 [-1.76, +0.32] | -0.03 [-0.10, +0.02] | +4.86 [+0.28, +9.99] |
| Ironclad | matched | 54 | 29.9% | -0.03 [-0.62, +0.46] | -0.67 [-1.87, +0.17] | -0.74 [-2.09, +0.34] | -0.03 [-0.11, +0.03] | +5.01 [+0.61, +10.10] |
| Silent | all | 61 | 31.8% | +0.18 [-0.12, +0.51] | +0.44 [-0.91, +1.75] | +0.59 [-0.82, +1.99] | -0.03 [-0.11, +0.03] | +9.31 [+3.99, +15.24] |
| Silent | matched | 42 | 24.7% | +0.27 [-0.07, +0.67] | +0.83 [-0.22, +2.36] | +1.07 [-0.11, +2.75] | -0.03 [-0.08, +0.01] | +10.93 [+4.90, +18.04] |

Among strictly matched fights, selecting by two simulated streams improved third-stream fight clears by an estimated 5.01 percentage points for Ironclad and 10.93 for Silent. Substituting the new draft network alone moved the same metrics by −0.03 and +0.27 points. The first comparison uses extra simulations unavailable to the network at decision time.

## Draft and combat

Observed picks are divided by actual offers. The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent runs. Difficulty, versions, offers and survival differ. These frequencies are diagnostics only.

| Card | Community | binary | practice | parent | joint | tail | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 34.9% (67/192) | 55.0% (121/220) | 51.4% (126/245) | 52.5% (127/242) | 51.0% (127/249) | 30.1% (74/246) | 54.1% (133/246) |
| Juggling | 11.1% | 21.1% (47/223) | 13.9% (36/259) | 19.8% (51/258) | 16.6% (41/247) | 21.2% (57/269) | 15.1% (39/258) | 22.6% (58/257) |
| Stoke | 49.7% | 12.5% (3/24) | 21.1% (12/57) | 28.1% (16/57) | 22.0% (13/59) | 20.3% (12/59) | 40.0% (20/50) | 25.9% (14/54) |
| Thrash | 39.7% | 16.0% (4/25) | 42.9% (21/49) | 18.9% (10/53) | 16.3% (8/49) | 14.0% (7/50) | 43.4% (23/53) | 14.6% (7/48) |
| Ironclad skip | — | 24.7% (1663/6741) | 8.2% (645/7878) | 5.3% (456/8541) | 6.2% (541/8748) | 6.2% (543/8815) | 5.8% (496/8515) | 6.3% (541/8628) |
| Acrobatics | 45.0% | 38.3% (62/162) | 47.6% (81/170) | 39.4% (78/198) | 35.9% (75/209) | 30.9% (58/188) | 18.1% (38/210) | 41.2% (84/204) |
| Adrenaline | 76.0% | 24.0% (6/25) | 60.9% (14/23) | 42.6% (20/47) | 43.1% (22/51) | 34.8% (16/46) | 47.9% (23/48) | 34.0% (16/47) |
| Corrosive Wave | 13.0% | 28.6% (10/35) | 51.2% (21/41) | 58.7% (27/46) | 54.3% (25/46) | 59.6% (31/52) | 26.9% (14/52) | 56.9% (29/51) |
| Envenom | 28.1% | 56.7% (17/30) | 33.3% (11/33) | 60.9% (28/46) | 51.1% (24/47) | 51.0% (26/51) | 26.1% (12/46) | 58.3% (28/48) |
| Grand Finale | 3.7% | 20.0% (4/20) | 15.8% (3/19) | 16.1% (5/31) | 18.8% (6/32) | 22.6% (7/31) | 33.3% (12/36) | 20.0% (6/30) |
| Master Planner | 15.2% | 34.8% (8/23) | 36.0% (9/25) | 27.5% (11/40) | 30.0% (12/40) | 23.7% (9/38) | 23.8% (10/42) | 25.6% (11/43) |
| Prepared | 37.7% | 37.7% (211/560) | 57.3% (337/588) | 50.5% (326/646) | 50.6% (338/668) | 51.2% (338/660) | 43.0% (293/682) | 51.3% (347/676) |
| Silent skip | — | 23.6% (1409/5965) | 5.8% (381/6526) | 7.4% (541/7311) | 8.0% (592/7395) | 8.3% (606/7328) | 8.2% (611/7410) | 8.1% (603/7442) |

The fixed-menu table changes only the graph at joint offers, retaining the same network scores.

| Card | Menus | Off | Standard | 4× |
| --- | --- | --- | --- | --- |
| BLOODLETTING | 242 | 28.9% | 48.3% | 51.2% |
| JUGGLING | 247 | 14.1% | 18.8% | 25.4% |
| STOKE | 59 | 27.1% | 26.6% | 27.5% |
| THRASH | 49 | 42.5% | 19.0% | 12.2% |
| ACROBATICS | 209 | 21.3% | 37.4% | 41.7% |
| ADRENALINE | 51 | 42.9% | 40.3% | 36.3% |
| CORROSIVE_WAVE | 46 | 27.1% | 50.2% | 53.8% |
| ENVENOM | 47 | 24.2% | 50.5% | 55.6% |
| GRAND_FINALE | 32 | 28.9% | 18.7% | 24.1% |
| MASTER_PLANNER | 40 | 20.8% | 22.7% | 23.5% |
| PREPARED | 668 | 42.6% | 51.3% | 51.5% |

Turning the graph off changed 69 of 128 first choices on fixed validation offers. Increasing the multiplier from one to four changed four. Changes in unaided card log odds along the graph direction were inconclusive for both heroes. The joint actor picked Master Planner in 12 runs and played it in four. It picked Corrosive Wave in 25 runs, played it in 16 and reused it within combat in four.

The [temperature audit](spirejoy/results/graph120-margin.json) found 11 actions across seven held menus that had less than 1% probability yet outperformed the parent distribution on all three streams. For ten, the search term contributed more than the raw policy to the gap against the original first choice. This is a small outcome-selected subset. Increasing temperature reduced saturation without changing the top action. The additional combat-target variant did not produce consistent gains.

Before the first Master Planner pick, the graph's discard-support group had zero, one or at least two entries on 30, 7 and 2 offers. At these same menus, average probability with the graph was 14.0%, 51.9% and 60.8%. Without it the corresponding values were 20.1%, 24.9% and 19.3%. The small groups do not establish internalization.

No run among the 22,000 attempts reached the rule threshold of 0.70, even without requiring a victory. The score cut-off is uncalibrated and separate from the target share of enjoyable wins. The threshold was kept fixed.

The [combat audit](spirejoy/results/graph120-joint-receipts.json) follows card instances and event order. Discard followed by productive draws and a repeated hit after exhaust are observational tests. Neither proves a causal mechanism or predicts a player rating.

| Silent | Discard turns | Draw ≥2 after | Used | Linked hit | ≥2 linked | Runs | ≥2 fights | Fights | Clears |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parent | 13765 | 1223 | 887 | 673 | 264 | 306 | 141 | 622 | 467 |
| joint | 14004 | 1150 | 825 | 611 | 245 | 277 | 141 | 566 | 421 |

| Actor | Fights | Burn | Hit after burn | Repeat name | Same instance | With redraw | Runs | Two consecutive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parent | 8975 | 8426 | 8355 | 7770 | 6058 | 5915 | 999 | 935 |
| joint | 9138 | 8539 | 8471 | 7868 | 6138 | 5987 | 999 | 944 |

## Reproduction

The [reproduction commands](spirejoy/GRAPH120.md#复核) run from spirejoy with the local simulator, scratch checkpoints and validated entry bank. [Verification](spirejoy/g120_release.py) checks the weights, menus, paired trials and extracted offline policies. Full research caches are local. No installation or live advisor replacement is performed.
