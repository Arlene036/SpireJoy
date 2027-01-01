# SpireJoy · Scratch 121

SpireJoy trains a shared Ironclad and Silent policy on A10. Both policy and navigation descend from [random initialization](spirejoy/results/graph103-origin.json). The experiment uses simulator outcomes, an independent terminal rule model and a directed knowledge graph. No author policy weights, human decisions or named card bonuses enter training.

**Research use only.** All eleven configurations recorded zero floor-one victories on 1,000 paired openings per hero. The share of enjoyable wins among wins is undefined. No live advisor was replaced. [Full report and commands](spirejoy/GRAPH121.md) · [Results](spirejoy/results/graph121.json) · [Sampling checks](spirejoy/results/graph121-audit.json)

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
              KL(q ‖ π) + 0.25 × pair ranking on pre-offset logits
              Act 3 ablation only → substitute 4 / 32 combat samples
              Build and Combat use separate optimizers
              Freeze the shared encoder, navigation and graph
~~~

Each bracket denotes a token. The two blocks share the first self-attention layer. Each decision then uses the appropriate private block, normalization and action head. During drafting, the graph reranks card actions using current needs and supply. It preserves total take probability and skip probability. Unmapped relationships between graph v0.115.0 and simulator v0.111.0 contribute no bias. Search estimates short-term outcomes for legal combat moves.

## Reward and training

[JoyRM](spirejoy/joyrm/settled30.py) scores effective burst damage, linked resource use, productive extra draws and supported reuse of card instances. Each component is bounded between zero and one. The terminal score is the mean over recorded fights. No term pays for low or high health, small decks, skips, graph agreement or specific picks.

$$
J_b=0.35B_b+0.30L_b+0.20F_b+0.15E_b,\qquad J=\frac{\sum_b J_b}{\max(1,N)}.
$$

The 128-batch comparison uses $W$ for binary and $J/2$ for the first 64 practice batches followed by $(W+J)/2$. Here $W$ marks full victory. No early rollout won, so [turning on the win term early](spirejoy/results/graph115-start.json) would have produced identical returns and weights. The benefit of delaying that term remains unidentified.

The common step-200 parent includes joint PPO and search distillation. From batch 153 its terminal return is $(W+0.90K+0.10J)/2$, where $K$ sums up to four top scores from cleared fights per act and divides by 12. For each of 422 Act 2 menus per tower, replay every legal action and evaluate three paired continuations with a fixed parent. Average the next fight, next three fights and terminal return with weights 0.50, 0.25 and 0.25. Local credit is $(1+J_b)/2$ on a clear and zero otherwise.

Shrink each centered action value by half its paired standard error, recenter it, scale by the root mean of the within-menu variances and clip to $[-2,2]$ to obtain $t$. Use the original action distribution $p$ to form the training target $q$. The second term compares raw logits $z$ before graph and search. A pair receives weight only when its return gap exceeds 0.005 in at least two streams. Subtract half a standard error from the mean gap, truncate at zero and normalize within each menu. A menu without qualifying pairs contributes zero ranking loss.

$$
q_a=0.2p_a+0.8\frac{p_a\exp(t_a)}{\sum_c p_c\exp(t_c)}
$$

$$
L=\mathbb E_s\left[D_{\rm KL}(q_s\parallel\pi_\theta(\cdot\mid s))+0.25\sum_{a,b}w_{ab}\log(1+\exp(z_b-z_a))\right].
$$

Each private tower takes 144 Adam steps, with 16 samples per hero per step. The KL control uses the same batches and omits the second term. The two Act 3 variants substitute two late menus per hero in each combat batch. Only those substituted menus switch from $J/2$ in no_win to $(J+W)/2$ in finals. Both use the joint build weights. [Training checks](spirejoy/results/graph121-training.json) · [Late update](spirejoy/results/graph121-curriculum.json)

## Results from floor one

Each row covers 1,000 paired A10 starts. A rule-qualified win requires a full victory with $J\ge0.70$. Exit deck size includes early losses. Off and boost use joint weights with a zero or fourfold graph multiplier. The early practice advantage over binary was 9.4 percentage points for Ironclad and 1.0 for Silent on Act 1 clears. Adding ranking to KL reduced Act 1 clears by 11 and 13 runs respectively.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 80 | 2 | 0 | 0.0% | 0.0% | — | 0.1868 | 16.9 | 0 |
| binary | Silent | 52 | 0 | 0 | 0.0% | 0.0% | — | 0.2193 | 18.3 | 0 |
| practice | Ironclad | 174 | 8 | 0 | 0.0% | 0.0% | — | 0.2342 | 19.5 | 0 |
| practice | Silent | 62 | 1 | 0 | 0.0% | 0.0% | — | 0.2814 | 20.0 | 0 |
| parent | Ironclad | 263 | 11 | 0 | 0.0% | 0.0% | — | 0.2402 | 20.5 | 0 |
| parent | Silent | 146 | 5 | 0 | 0.0% | 0.0% | — | 0.2824 | 20.8 | 0 |
| kl | Ironclad | 281 | 12 | 0 | 0.0% | 0.0% | — | 0.2455 | 20.7 | 0 |
| kl | Silent | 153 | 1 | 0 | 0.0% | 0.0% | — | 0.2879 | 20.8 | 0 |
| build_only | Ironclad | 276 | 16 | 0 | 0.0% | 0.0% | — | 0.2412 | 20.5 | 0 |
| build_only | Silent | 154 | 0 | 0 | 0.0% | 0.0% | — | 0.2877 | 20.8 | 0 |
| combat_only | Ironclad | 268 | 13 | 0 | 0.0% | 0.0% | — | 0.2415 | 20.7 | 0 |
| combat_only | Silent | 152 | 1 | 0 | 0.0% | 0.0% | — | 0.2829 | 20.8 | 0 |
| joint | Ironclad | 270 | 12 | 0 | 0.0% | 0.0% | — | 0.2394 | 20.3 | 0 |
| joint | Silent | 140 | 0 | 0 | 0.0% | 0.0% | — | 0.2857 | 20.6 | 0 |
| no_win | Ironclad | 268 | 15 | 0 | 0.0% | 0.0% | — | 0.2399 | 20.3 | 0 |
| no_win | Silent | 137 | 0 | 0 | 0.0% | 0.0% | — | 0.2855 | 20.6 | 0 |
| finals | Ironclad | 269 | 15 | 0 | 0.0% | 0.0% | — | 0.2399 | 20.4 | 0 |
| finals | Silent | 138 | 0 | 0 | 0.0% | 0.0% | — | 0.2854 | 20.6 | 0 |
| off | Ironclad | 214 | 5 | 0 | 0.0% | 0.0% | — | 0.2349 | 19.9 | 0 |
| off | Silent | 149 | 1 | 0 | 0.0% | 0.0% | — | 0.2832 | 20.7 | 0 |
| boost | Ironclad | 259 | 10 | 0 | 0.0% | 0.0% | — | 0.2353 | 20.2 | 0 |
| boost | Silent | 136 | 1 | 0 | 0.0% | 0.0% | — | 0.2860 | 20.7 | 0 |

## Drafting and observed play

The [community comparison](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent A10 runs. Each fraction is the number of picks divided by offers. The skip denominator counts reward menus. Opportunities and survival differ across configurations. These data are for evaluation only.

| Card | Community | binary | practice | parent | kl | joint | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 38.2% (71/186) | 54.9% (112/204) | 47.3% (114/241) | 41.8% (100/239) | 41.9% (93/222) | 24.2% (53/219) | 49.6% (117/236) |
| Juggling | 11.1% | 25.4% (51/201) | 20.4% (52/255) | 24.8% (61/246) | 23.6% (65/276) | 21.3% (59/277) | 11.5% (30/260) | 25.6% (69/270) |
| Stoke | 49.7% | 15.4% (4/26) | 24.3% (9/37) | 19.4% (12/62) | 19.4% (12/62) | 25.5% (13/51) | 14.8% (8/54) | 25.9% (14/54) |
| Thrash | 39.7% | 29.7% (11/37) | 25.0% (11/44) | 32.1% (18/56) | 28.8% (19/66) | 32.1% (18/56) | 52.5% (21/40) | 24.5% (13/53) |
| Ironclad skip | — | 24.3% (1593/6559) | 8.3% (654/7914) | 5.6% (480/8589) | 6.6% (582/8873) | 8.1% (702/8676) | 7.5% (617/8235) | 8.1% (701/8606) |
| Acrobatics | 45.0% | 32.9% (55/167) | 45.3% (81/179) | 42.0% (89/212) | 38.8% (83/214) | 37.4% (80/214) | 17.8% (36/202) | 39.1% (84/215) |
| Adrenaline | 76.0% | 28.0% (7/25) | 54.2% (13/24) | 48.6% (18/37) | 44.7% (17/38) | 40.5% (15/37) | 42.9% (15/35) | 37.1% (13/35) |
| Corrosive Wave | 13.0% | 29.6% (8/27) | 62.5% (20/32) | 44.1% (15/34) | 41.2% (14/34) | 42.5% (17/40) | 20.5% (8/39) | 46.3% (19/41) |
| Envenom | 28.1% | 31.6% (6/19) | 39.1% (9/23) | 54.3% (19/35) | 47.1% (16/34) | 43.2% (16/37) | 27.8% (10/36) | 50.0% (18/36) |
| Grand Finale | 3.7% | 13.0% (3/23) | 9.1% (2/22) | 17.9% (7/39) | 21.1% (8/38) | 16.7% (6/36) | 34.0% (16/47) | 19.5% (8/41) |
| Master Planner | 15.2% | 18.8% (3/16) | 48.1% (13/27) | 36.8% (14/38) | 24.4% (10/41) | 16.2% (6/37) | 25.7% (9/35) | 25.0% (9/36) |
| Prepared | 37.7% | 31.4% (176/560) | 58.3% (361/619) | 51.7% (350/677) | 51.7% (357/691) | 52.4% (361/689) | 43.3% (300/693) | 52.3% (358/685) |
| Silent skip | — | 24.4% (1447/5941) | 6.8% (443/6499) | 7.3% (534/7313) | 8.0% (587/7356) | 9.2% (667/7258) | 8.8% (644/7322) | 8.6% (624/7270) |

On 99 held Act 2 menus, removing the graph changed 59 first choices. Quadrupling its weight changed one. Switching from KL to joint changed zero. Evidence for learning the same ranking without the graph remains weak. The table below holds joint offers fixed and changes the graph multiplier at inference.

| Card | Menus | Off | Standard | 4× |
| --- | --- | --- | --- | --- |
| BLOODLETTING | 222 | 26.1% | 44.9% | 47.3% |
| JUGGLING | 277 | 15.0% | 20.7% | 26.8% |
| STOKE | 51 | 27.2% | 24.3% | 22.0% |
| THRASH | 56 | 39.7% | 27.4% | 21.5% |
| ACROBATICS | 214 | 20.9% | 36.8% | 42.9% |
| ADRENALINE | 37 | 45.2% | 40.5% | 34.0% |
| CORROSIVE_WAVE | 40 | 27.0% | 39.9% | 45.8% |
| ENVENOM | 37 | 24.4% | 46.2% | 51.8% |
| GRAND_FINALE | 36 | 28.8% | 23.8% | 26.3% |
| MASTER_PLANNER | 37 | 22.3% | 23.1% | 26.2% |
| PREPARED | 689 | 42.3% | 52.8% | 52.4% |

Only one of six Silent runs that picked Master Planner played it. Corrosive Wave saw play in ten of seventeen such runs and repeated use in one. Discard followed by draws and a linked hit occurred in 302 joint runs. The [combat audit](spirejoy/results/graph121-joint-receipts.json) tracks event order and instances. It does not establish which item was essential or predict a human rating.

| Silent | Discard turns | Draw ≥2 after | Used | Linked hit | ≥2 linked | Runs | ≥2 fights | Fights | Clears |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parent | 13733 | 1175 | 855 | 632 | 253 | 290 | 135 | 593 | 453 |
| joint | 13826 | 1244 | 905 | 710 | 308 | 302 | 144 | 654 | 500 |

| Actor | Fights | Burn | Hit after burn | Repeat name | Same instance | With redraw | Runs | Two consecutive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parent | 9051 | 8514 | 8428 | 7877 | 6219 | 6018 | 1000 | 934 |
| joint | 9106 | 8528 | 8436 | 7898 | 6207 | 6053 | 1000 | 946 |

## Can the late policy use win feedback?

The [verified training forks](spirejoy/results/graph121-proof.json) yielded 12 wins from two Ironclad openings and none for Silent. Only [eight combat updates](spirejoy/results/graph121-signal.json) had directly different targets when the win term was enabled. On 46 independent Act 3 prefixes and three new streams, none of five autonomous policies won a run. These 690 continuations are separate from the floor-one panel.

For the four menus with any initial forced win, evaluate each action on 12 further streams. Values below weight the new win rates by the finals policy at just the first move, with the parent acting thereafter. Outcome selection makes this a diagnostic only.

| Hero | Actions | Search 0.3 | Search 1.0 | No search 0.3 | No search 1.0 | Uniform |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 7 | 16.2760% | 14.4003% | 16.5896% | 14.4796% | 13.0952% |
| Ironclad | 15 | <0.0001% | 0.2655% | 7.3967% | 6.8297% | 11.1111% |
| Silent | 11 | 7.1562% | 5.7360% | 7.3880% | 4.0455% | 3.0303% |
| Silent | 12 | 0.7305% | 5.2776% | 4.5446% | 8.7640% | 9.0278% |

On the full held prefix set, first-fight clear rates give no consistent support for removing search. Differences below are percentage points against search at temperature 0.30, with paired 95% bootstrap intervals by opening. Warm uses 1.0. [Search audit](spirejoy/results/graph121-bias.json)

| Hero | Starts | Mean top p | Clear first | Warm | No search | Both | Uniform |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 34 | 93.9% | 7.8% | -0.14 [-0.41, +0.01] | -0.93 [-2.45, +0.00] | -1.18 [-3.09, +0.13] | -0.93 [-4.56, +2.21] |
| Silent | 12 | 91.7% | 16.6% | -0.55 [-2.28, +0.55] | -0.20 [-3.99, +3.76] | +0.45 [-2.98, +3.92] | -1.14 [-5.39, +2.82] |

## Reproduction

Run the [commands](spirejoy/GRAPH121.md#复核) from spirejoy with the local simulator, original self-play caches and verified scratch checkpoints. [Release checks](spirejoy/g121_release.py) verify weights and replay extracted policies on both heroes. Raw trajectories and full caches remain local.
