# SpireJoy · Scratch 122

SpireJoy trains one Transformer policy for Ironclad and Silent on A10. The two towers share a state encoder. An independent terminal rule model scores realized effects. A directed knowledge graph adjusts card rankings while preserving skip probability. Both policy and navigation descend from [random initialization](spirejoy/results/graph103-origin.json). No author policy weights, human actions, named card bonuses, deck size rewards or remaining health rewards enter training.

**Research use only.** The primary policy won 0/1,000 floor-one runs per hero. Its share of enjoyable wins among wins is undefined. The live assistant is unchanged. [Full report](spirejoy/GRAPH122.md) · [Results](spirejoy/results/graph122.json) · [Sampling checks](spirejoy/results/graph122-audit.json)

## Policy and inputs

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
        Take mass, skip    Rank cards        Search × f(D)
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

 FIT          Build 2B                       Combat 2C
              [A] [B] [C] [Skip]             [One Act 2 boss entry]
              Each legal option                 │
                 │                           8 autonomous continuations
              3 paired continuations         Include all multi-option steps
                 │                              │
              Run finished → rule JoyRM + observed outcomes
                 │                              │
              KL(target || policy)           Clipped PPO + KL(old || new)
              Retain fitted block            Fit f(D) in a separate run

              Shared layers, navigation, graph and rule model stay fixed.
~~~

## What the policy learns

The terminal scorer measures bounded burst output $B$, productive links $L$, usable extra draw $F$ and instance reuse $E$. The run score $J$ averages the fight scores $J_b$ over all fights. $K$ sums the four largest scores among cleared fights per act, divided by 12. $W$ indicates a full win.

$$
J_b=0.35B_b+0.30L_b+0.20F_b+0.15E_b,\quad
R=(W+0.90K+0.10J)/2.
$$

The **binary** reference uses win-only returns for 128 batches. **Practice** uses $J/2$ through batch 64 and $(J+W)/2$ through batch 128. All early trajectories lost. Introducing the win term from the first batch would have given the same early returns. The experiment identifies the benefit of early feedback but cannot isolate a benefit of delaying win rewards.

**Parent** continues scratch training to batch 200. **Build only** uses the private build block fitted to 422 all-action menus. Each option has three paired continuations. The build loss is KL from a return-tilted target to the policy. The target keeps 20% of the original distribution. **Sequence** updates only the private combat block, normalization and head. Each of 256 Act 2 boss entries has eight autonomous continuations. Each sampled decision in that fight gets the continuation's advantage relative to the other seven. $c_i$ denotes clearing the boss.

$$
Y_i=0.5R_i+0.25c_i(1+J_{b,i}),\quad
A_i=Y_i-\frac{\sum_{k\ne i}Y_k}{7}.
$$

$$
L=\mathbb E[-\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)+0.05D_{\rm KL}(\pi_{\rm old}\parallel\pi_\theta)].
$$

Combat uses two epochs with batches of up to 96 actions and Adam at 0.0001. **Varied** changes only the planner simulations during data collection. **Focus** amplifies each cleared fight's deviation from the mean score of all clears at that entry. This tenfold within-group contrast preserves the mean advantages of both outcome groups. Focus was added after inspecting gradient alignment.

**Uniform** and **gain** fit a constant or linear multiplier on planner offsets using the same objective with fixed weights. The linear multiplier is $1.017072-0.036145D$, where $D$ averages each option's normalized score range across three simulated worlds. **Combat only** combines sequence and gain. **Joint** combines combat only and build only. The modules are fitted separately after shared training. **Off** and **boost** change only the inference graph coefficient to zero or four times its usual value. [Training checks](spirejoy/results/graph122-training.json) · [Search study](spirejoy/results/graph122-varied.json) · [Contrast test](spirejoy/results/graph122-focus.json)

## Full runs

Each row covers 1,000 paired A10 starts per hero and configuration. All 13 configurations reuse the same openings and recorded 0 full wins in total. A rule-qualified win requires a full victory and $J\ge0.70$. Ending deck sizes include early deaths. No human enjoyment rating is inferred from this threshold.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 84 | 2 | 0 | 0.0% | 0.0% | — | 0.1867 | 16.8 | 0 |
| binary | Silent | 43 | 0 | 0 | 0.0% | 0.0% | — | 0.2205 | 18.4 | 0 |
| practice | Ironclad | 194 | 12 | 0 | 0.0% | 0.0% | — | 0.2312 | 19.4 | 0 |
| practice | Silent | 78 | 2 | 0 | 0.0% | 0.0% | — | 0.2833 | 20.1 | 0 |
| parent | Ironclad | 238 | 10 | 0 | 0.0% | 0.0% | — | 0.2359 | 20.4 | 0 |
| parent | Silent | 154 | 3 | 0 | 0.0% | 0.0% | — | 0.2850 | 20.9 | 0 |
| build_only | Ironclad | 240 | 15 | 0 | 0.0% | 0.0% | — | 0.2372 | 20.4 | 0 |
| build_only | Silent | 145 | 1 | 0 | 0.0% | 0.0% | — | 0.2855 | 20.7 | 0 |
| sequence | Ironclad | 224 | 8 | 0 | 0.0% | 0.0% | — | 0.2331 | 20.2 | 0 |
| sequence | Silent | 165 | 4 | 0 | 0.0% | 0.0% | — | 0.2851 | 20.9 | 0 |
| gain | Ironclad | 239 | 10 | 0 | 0.0% | 0.0% | — | 0.2359 | 20.4 | 0 |
| gain | Silent | 150 | 4 | 0 | 0.0% | 0.0% | — | 0.2850 | 20.9 | 0 |
| uniform | Ironclad | 240 | 11 | 0 | 0.0% | 0.0% | — | 0.2359 | 20.4 | 0 |
| uniform | Silent | 154 | 3 | 0 | 0.0% | 0.0% | — | 0.2849 | 20.9 | 0 |
| combat_only | Ironclad | 227 | 6 | 0 | 0.0% | 0.0% | — | 0.2330 | 20.2 | 0 |
| combat_only | Silent | 165 | 3 | 0 | 0.0% | 0.0% | — | 0.2855 | 21.0 | 0 |
| joint | Ironclad | 230 | 13 | 0 | 0.0% | 0.0% | — | 0.2356 | 20.2 | 0 |
| joint | Silent | 149 | 1 | 0 | 0.0% | 0.0% | — | 0.2854 | 20.8 | 0 |
| off | Ironclad | 217 | 7 | 0 | 0.0% | 0.0% | — | 0.2371 | 20.1 | 0 |
| off | Silent | 145 | 1 | 0 | 0.0% | 0.0% | — | 0.2798 | 20.6 | 0 |
| boost | Ironclad | 240 | 9 | 0 | 0.0% | 0.0% | — | 0.2353 | 20.3 | 0 |
| boost | Silent | 155 | 5 | 0 | 0.0% | 0.0% | — | 0.2807 | 20.7 | 0 |
| varied | Ironclad | 242 | 10 | 0 | 0.0% | 0.0% | — | 0.2364 | 20.3 | 0 |
| varied | Silent | 162 | 2 | 0 | 0.0% | 0.0% | — | 0.2852 | 21.0 | 0 |
| focus | Ironclad | 221 | 6 | 0 | 0.0% | 0.0% | — | 0.2325 | 20.2 | 0 |
| focus | Silent | 158 | 4 | 0 | 0.0% | 0.0% | — | 0.2842 | 21.0 | 0 |

No run reached the 0.70 rule threshold even before requiring a win. Late engines may be diluted by averaging over early fights. Late-game coverage is also sparse. The threshold remains fixed, and the experiment cannot resolve the two effects.

## Card selection

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent standard solo A10 runs in Spire Codex v0.111.0. Each pick rate is conditional on an offer. Community records are evaluation context only. The graph targets v0.115.0 and uses available mappings to simulator v0.111.0.

| Card | Community | binary | practice | parent | joint | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 34.1% (63/185) | 55.0% (122/222) | 53.7% (138/257) | 50.4% (129/256) | 31.6% (75/237) | 55.6% (143/257) |
| Juggling | 11.1% | 24.3% (46/189) | 18.2% (45/247) | 21.2% (60/283) | 18.4% (52/282) | 13.8% (37/269) | 22.0% (62/282) |
| Stoke | 49.7% | 8.0% (2/25) | 16.4% (9/55) | 18.5% (12/65) | 10.9% (6/55) | 35.1% (20/57) | 7.6% (5/66) |
| Thrash | 39.7% | 20.6% (7/34) | 32.7% (17/52) | 24.6% (15/61) | 25.4% (15/59) | 42.0% (21/50) | 25.4% (16/63) |
| Ironclad skip | — | 24.5% (1601/6530) | 8.4% (670/7932) | 5.8% (499/8556) | 6.5% (556/8509) | 6.4% (534/8401) | 6.4% (546/8588) |
| Acrobatics | 45.0% | 37.1% (65/175) | 54.2% (104/192) | 49.3% (106/215) | 39.8% (86/216) | 23.7% (49/207) | 41.7% (90/216) |
| Adrenaline | 76.0% | 40.0% (6/15) | 50.0% (12/24) | 43.6% (17/39) | 30.3% (10/33) | 51.9% (14/27) | 31.4% (11/35) |
| Corrosive Wave | 13.0% | 53.8% (14/26) | 38.5% (10/26) | 61.4% (27/44) | 59.5% (25/42) | 22.5% (9/40) | 59.0% (23/39) |
| Envenom | 28.1% | 31.8% (7/22) | 24.0% (6/25) | 34.9% (15/43) | 42.6% (20/47) | 16.2% (6/37) | 45.2% (19/42) |
| Grand Finale | 3.7% | 17.4% (4/23) | 25.7% (9/35) | 22.0% (9/41) | 10.0% (4/40) | 17.1% (7/41) | 15.4% (6/39) |
| Master Planner | 15.2% | 16.7% (3/18) | 9.1% (2/22) | 36.6% (15/41) | 38.2% (13/34) | 25.7% (9/35) | 32.5% (13/40) |
| Prepared | 37.7% | 40.0% (217/542) | 59.6% (324/544) | 55.2% (339/614) | 53.5% (326/609) | 45.2% (281/621) | 50.2% (305/608) |
| Silent skip | — | 23.0% (1360/5912) | 6.5% (422/6518) | 6.9% (504/7301) | 7.9% (580/7318) | 8.4% (608/7255) | 8.1% (594/7335) |

The graph changes 61 of 99 fixed top choices. Quadrupling its strength changes one more. A build update changes 15 top choices with the graph off and three with it on. Shift is the signed change in unaided log odds along graph preferences. Paired intervals include zero for both heroes. The final column estimates the value of replacing one pick with the graph on. [Fixed offers](spirejoy/results/graph122-graphfit.json)

| Hero | Menus | Graph off flips | 4× flips | Update flips off | Update flips on | Active | Opposed | Shift ×100 | Graph Δy ×100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 52 | 33 | 1 | 9 | 2 | 50 | 51.3% | +2.004 [-2.538, +6.633] | -0.007 [-0.864, +0.877] |
| Silent | 47 | 28 | 0 | 6 | 1 | 42 | 53.6% | -0.529 [-4.479, +3.476] | +0.911 [+0.141, +1.754] |

### Did the policy use its picks?

Counts are runs per hero. A legal opportunity requires a multi-option play menu after the first pick. A play can be automatic or forced. [Replay checks](spirejoy/results/graph122-opportunity.json)

| Card | Arm | Picked | Draw seen | Legal menu | Top once | Selected | Played | Legal but unused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CORROSIVE_WAVE | parent | 27 | 26 | 26 | 19 | 19 | 19 | 7 |
| GRAND_FINALE | parent | 9 | 9 | 3 | 3 | 3 | 3 | 0 |
| JUGGLING | parent | 58 | 56 | 56 | 34 | 31 | 32 | 24 |
| MASTER_PLANNER | parent | 15 | 14 | 13 | 2 | 1 | 1 | 12 |
| STOKE | parent | 12 | 12 | 12 | 11 | 11 | 11 | 1 |
| THRASH | parent | 15 | 15 | 15 | 13 | 14 | 14 | 1 |
| CORROSIVE_WAVE | joint | 25 | 25 | 25 | 16 | 15 | 15 | 10 |
| GRAND_FINALE | joint | 4 | 4 | 2 | 2 | 2 | 2 | 0 |
| JUGGLING | joint | 51 | 51 | 51 | 27 | 24 | 25 | 26 |
| MASTER_PLANNER | joint | 13 | 12 | 11 | 2 | 2 | 2 | 9 |
| STOKE | joint | 6 | 5 | 5 | 5 | 5 | 5 | 0 |
| THRASH | joint | 15 | 15 | 15 | 14 | 14 | 14 | 1 |

## What drives the initial combat update?

Each term contributes its projection onto the total initial gradient over action logits. The cosine compares that gradient with the immediate boss-clear term alone. The last column compares squared gradient norms after retaining only within-entry differences among cleared continuations. These numbers describe the first loss evaluation before the network Jacobian and optimizer. [Credit analysis](spirejoy/results/graph122-credit.json)

| Hero | Probe RNG | Decisions | W | K | J | Boss clear | Clear × fight J | Cosine to clear only | Within-clear squared ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | fixed | 27337 | 0.00% | 8.27% | 0.24% | 56.53% | 34.96% | 0.9893 | 1.054% |
| Ironclad | varied | 27476 | 0.48% | 8.55% | 0.21% | 54.55% | 36.21% | 0.9836 | 2.120% |
| Ironclad | focus | 27337 | 0.00% | 4.83% | 0.14% | 33.22% | 61.82% | 0.7626 | 41.207% |
| Silent | fixed | 39773 | 0.00% | 7.60% | 0.11% | 52.68% | 39.61% | 0.9944 | 0.351% |
| Silent | varied | 39429 | 0.00% | 7.93% | 0.17% | 53.47% | 38.43% | 0.9905 | 0.764% |
| Silent | focus | 39773 | 0.00% | 6.33% | 0.10% | 43.87% | 49.70% | 0.9033 | 17.786% |

### Held Act 2 boss continuations

Use three new streams per restored entry and cluster comparisons by opening. Each hero has a selected set of prior boss arrivals. These estimates do not measure floor-one performance. Intervals are paired 95% bootstrap intervals without multiplicity adjustment.

| Hero | Arm | Starts | Runs | Boss clears | Clear rate | Run wins | Joy wins | Contrast | Clear Δ pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent | 219 | 657 | 116 | 17.7% | 0 | 0 | — | — |
| Ironclad | sequence | 219 | 657 | 112 | 17.0% | 0 | 0 | sequence-parent | -0.609 [-1.218, -0.152] |
| Ironclad | varied | 219 | 657 | 113 | 17.2% | 0 | 0 | varied-parent | -0.457 [-1.065, +0.152] |
| Ironclad | gain | 219 | 657 | 115 | 17.5% | 0 | 0 | gain-uniform | +0.000 [+0.000, +0.000] |
| Ironclad | uniform | 219 | 657 | 115 | 17.5% | 0 | 0 | — | — |
| Ironclad | combat_only | 219 | 657 | 112 | 17.0% | 0 | 0 | combat_only-parent | -0.609 [-1.218, -0.152] |
| Silent | parent | 66 | 198 | 15 | 7.6% | 0 | 0 | — | — |
| Silent | sequence | 66 | 198 | 17 | 8.6% | 0 | 0 | sequence-parent | +1.010 [+0.000, +2.525] |
| Silent | varied | 66 | 198 | 17 | 8.6% | 0 | 0 | varied-parent | +1.010 [+0.000, +2.525] |
| Silent | gain | 66 | 198 | 15 | 7.6% | 0 | 0 | gain-uniform | +0.000 [+0.000, +0.000] |
| Silent | uniform | 66 | 198 | 15 | 7.6% | 0 | 0 | — | — |
| Silent | combat_only | 66 | 198 | 17 | 8.6% | 0 | 0 | combat_only-parent | +1.010 [+0.000, +2.525] |

| Hero | Trials per arm | Sequence clears | Focus clears | Δ clear pp | Δ fight J ×100 | Both clear | Starts | Both Δ J ×100 | Focus wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 657 | 112 | 114 | +0.304 [-0.609, +1.218] | -0.054 [-0.228, +0.100] | 109 | 44 | +0.200 [-0.076, +0.540] | 0 |
| Silent | 198 | 17 | 16 | -0.505 [-1.515, +0.000] | -0.052 [-0.316, +0.242] | 16 | 8 | +0.000 [+0.000, +0.000] | 0 |

## Reproduction

Run the [commands](spirejoy/GRAPH122.md#复核) from spirejoy with the local simulator, original self-play caches and verified scratch checkpoints. [Release checks](spirejoy/g122_release.py) verify weights and replay each extracted policy on both heroes. Full logs and inference binaries stay local.
