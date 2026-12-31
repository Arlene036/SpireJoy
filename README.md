# SpireJoy · Scratch 110

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. A directed knowledge graph changes how the policy ranks offered cards. A separate rule model evaluates observed battles at run end. Both heroes share weights. The project trains from random initialization without author policy weights, human gameplay decisions or player ratings.

**Research checkpoint.** The outcome-sensitive selector increased the number of Silent training menus with mixed battle results from 15 to 22 out of 48. Full cleared Act 2 in 5 of 1,000 Ironclad runs and 0 of 1,000 Silent runs. The uniform selector cleared 11 and 1. Both paired intervals include zero. No policy won a run in 34,000 paired attempts across 17 configurations. The share of joyful wins remains undefined. There is no evidence to replace the running advisor.

On fixed draft menus with graph distinctions, the graph changed the leading card for 41/80 Ironclad and 31/80 Silent decisions. With the graph disabled, the Silent network's ordering agreement rose from 54.0% to 59.2%. The historical restart control reached 59.0%, leaving the cause unresolved.

[Chinese research report](spirejoy/GRAPH110.md) · [Experiment design](spirejoy/GRAPH110_PLAN.md) · [A10 results](spirejoy/results/graph110.json) · [Graph probes](spirejoy/results/graph110-audit.json) · [Card use](spirejoy/results/graph110-full-receipts.json)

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
              Each arm also fits 96 batches from fixed self-play
              Select 3 menus within each sampled Act 2 or Act 3 fight
                  [M1]                 [M2]               [M3]
                     └─ each legal option × 2 random streams ─┘
                                    │
                 Random menu (Local) or most repeatable gap (Full)
                                    │
                 Fresh rollouts at that menu → joint PPO above

 INDEPENDENT  [Battle 1] ... [Battle N] → effective burst, links, flow, reuse
 RULE JOYRM   One score J after the run. No policy weights or graph input.
              Batches 1–64       J / 2
              Batches 65–176    (J + run win) / 2
~~~

A decision passes through the shared block and its tower's second block. Self-attention uses the token states as the source of queries, keys and values. The action heads score all legal options. A separately fitted map and camp policy stays fixed during the final updates. The graph rescales probabilities within card offers using the current deck and directed supply and gap features. It preserves the total take probability, including when the graph is multiplied by four. The graph uses v0.115.0 content with the available simulator mappings for v0.111.0. Missing edges add no bias.

## Training and credit

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:176}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g110_train.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL.

The [initialization audit](spirejoy/results/graph110-training.json) recreates 47 tensors. The [first stage](spirejoy/results/graph110-stages.json) removes the run win flag before computing policy advantages. Search can still assess local fight outcomes. The 128-batch pure win and staged references have the same batch count. The pure win policy had too little signal for a main optimizer step in its first 64 batches. The staged policy took 128 steps in that period. The comparison includes this difference in update frequency.

| Policy | Training batches | Signal or intervention |
| --- | --- | --- |
| win64, binary | 64, 128 | Full victory only |
| joy64, practice | 64, 128 | Joy only for 64 batches, then the mixed return |
| parent | 152 | Joint PPO and combat distillation |
| control | 176 | Historical restart points |
| local | 176 | New self-play paths, uniformly sampled combat menus |
| full | 176 | Same paths and fights, prioritizing repeatable outcome gaps |

## Matched training

All three 176-batch arms start from the same self-trained parent. The last 24 batches each use 16 pairs of rollouts across the two heroes. Each batch adds 48 combat distillation updates on successful online fights and 96 [archive updates](spirejoy/g106_train.py) with 64 examples each. The archive balances the two heroes and early versus later encounters. It includes unsuccessful attempts. Optimizer counts match across arms. The branch count varies with the number of legal actions at each sampled menu.

The [pilot](spirejoy/g110_plan.py) sampled three legal decision points per encounter in 96 training cases across Acts 2 and 3. Each action received two paired trials, yielding 3,174 simulated continuations. The selector asks whether the same action pair produced differences of the same sign on both trials. It ranks menus by run wins, then current fight clears, then progress across the next three fights. Ties keep the first shuffled point. This changed 21 of 96 points. The selector supplies only a restart position. The learner tries every legal action again on fresh streams. No named card target or pilot action enters the loss.

The [frozen retest](spirejoy/results/graph110-recheck.json) reran changed positions with four independent streams in two pairs. The [random pair check](spirejoy/results/graph110-pairs.json) averages over all unordered action pairs so a larger menu cannot win simply by having more pairs. Rates use equal weights per trial pair. The difference and interval use equal weights per opening. These are training positions.

| Hero | Starts | Changed | L any pair | F any pair | L random pair | F random pair | Paired Δ by start |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 7 | 9 | 66.7% (12/18) | 38.9% (7/18) | 37.5% | 15.3% | -23.57 [-42.77, -6.82] |
| Silent | 8 | 12 | 20.8% (5/24) | 87.5% (21/24) | 9.7% | 38.8% | +25.40 [+4.11, +47.73] |

## Paired A10 evaluation

Each actor uses the same 1,000 held starts per hero. The main comparison is Full versus Local on Act 2 clear. The main panel has 30,000 attempts, plus 4,000 for the 64-batch probes. A joyful win requires a full win and mean J ≥ 0.70. This proxy lacks independent human validation. A dash marks an undefined denominator. Exit size includes defeats.

The _net variants remove combat search. Off removes graph reranking from Full. Boost multiplies graph adjustments by four. Stock, Extra and Saving run Control, Local and Full with combat sampling temperature 0.30 and a higher potion cost in search. Both inference settings change together.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 70 | 2 | 0 | 0.0% | 0.0% | — | 0.1845 | 16.7 | 0 |
| binary | Silent | 35 | 0 | 0 | 0.0% | 0.0% | — | 0.2078 | 18.2 | 0 |
| practice | Ironclad | 129 | 5 | 0 | 0.0% | 0.0% | — | 0.2257 | 18.8 | 0 |
| practice | Silent | 47 | 1 | 0 | 0.0% | 0.0% | — | 0.2730 | 19.7 | 0 |
| parent | Ironclad | 195 | 7 | 0 | 0.0% | 0.0% | — | 0.2372 | 19.6 | 0 |
| parent | Silent | 105 | 1 | 0 | 0.0% | 0.0% | — | 0.2850 | 20.4 | 0 |
| control | Ironclad | 209 | 8 | 0 | 0.0% | 0.0% | — | 0.2434 | 20.0 | 0 |
| control | Silent | 113 | 2 | 0 | 0.0% | 0.0% | — | 0.2919 | 20.6 | 0 |
| local | Ironclad | 203 | 11 | 0 | 0.0% | 0.0% | — | 0.2345 | 19.8 | 0 |
| local | Silent | 89 | 1 | 0 | 0.0% | 0.0% | — | 0.2814 | 20.3 | 0 |
| full | Ironclad | 208 | 5 | 0 | 0.0% | 0.0% | — | 0.2364 | 19.8 | 0 |
| full | Silent | 107 | 0 | 0 | 0.0% | 0.0% | — | 0.2794 | 20.4 | 0 |
| parent_net | Ironclad | 25 | 0 | 0 | 0.0% | 0.0% | — | 0.1830 | 16.9 | 0 |
| parent_net | Silent | 10 | 0 | 0 | 0.0% | 0.0% | — | 0.2235 | 18.2 | 0 |
| control_net | Ironclad | 26 | 0 | 0 | 0.0% | 0.0% | — | 0.1896 | 17.2 | 0 |
| control_net | Silent | 4 | 0 | 0 | 0.0% | 0.0% | — | 0.2307 | 18.4 | 0 |
| local_net | Ironclad | 28 | 0 | 0 | 0.0% | 0.0% | — | 0.1844 | 17.1 | 0 |
| local_net | Silent | 6 | 0 | 0 | 0.0% | 0.0% | — | 0.2246 | 18.4 | 0 |
| full_net | Ironclad | 26 | 0 | 0 | 0.0% | 0.0% | — | 0.1829 | 17.0 | 0 |
| full_net | Silent | 4 | 0 | 0 | 0.0% | 0.0% | — | 0.2238 | 18.4 | 0 |
| off | Ironclad | 191 | 3 | 0 | 0.0% | 0.0% | — | 0.2327 | 19.7 | 0 |
| off | Silent | 89 | 0 | 0 | 0.0% | 0.0% | — | 0.2728 | 20.2 | 0 |
| boost | Ironclad | 210 | 9 | 0 | 0.0% | 0.0% | — | 0.2345 | 19.9 | 0 |
| boost | Silent | 119 | 0 | 0 | 0.0% | 0.0% | — | 0.2774 | 20.5 | 0 |
| stock | Ironclad | 259 | 6 | 0 | 0.0% | 0.0% | — | 0.2513 | 20.5 | 0 |
| stock | Silent | 125 | 1 | 0 | 0.0% | 0.0% | — | 0.2984 | 20.8 | 0 |
| extra | Ironclad | 243 | 12 | 0 | 0.0% | 0.0% | — | 0.2442 | 20.4 | 0 |
| extra | Silent | 116 | 2 | 0 | 0.0% | 0.0% | — | 0.2856 | 20.7 | 0 |
| saving | Ironclad | 255 | 10 | 0 | 0.0% | 0.0% | — | 0.2445 | 20.6 | 0 |
| saving | Silent | 115 | 2 | 0 | 0.0% | 0.0% | — | 0.2841 | 20.6 | 0 |

Differences are in percentage points with 95% intervals from 3,000 bootstrap samples of matched starts. These intervals exclude variation across training seeds. Secondary comparisons are exploratory.

| Hero | Contrast | Win-only J | Staged J | Win-only Act 1 | Staged Act 1 | Δ Act 1 | Δ Act 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | joy64 − win64 | 0.1837 | 0.2082 | 67 | 112 | +4.50 [+2.30, +6.80] | +0.00 [-0.30, +0.30] |
| Ironclad | practice − binary | 0.1845 | 0.2257 | 70 | 129 | +5.90 [+3.40, +8.20] | +0.30 [-0.20, +0.80] |
| Silent | joy64 − win64 | 0.2083 | 0.2336 | 31 | 40 | +0.90 [-0.40, +2.30] | +0.00 [+0.00, +0.00] |
| Silent | practice − binary | 0.2078 | 0.2730 | 35 | 47 | +1.20 [-0.50, +3.00] | +0.10 [+0.00, +0.30] |

| Difference | Hero | Act 1 | Act 2 |
| --- | --- | --- | --- |
| practice-binary | Ironclad | +5.90 [+3.40, +8.20] | +0.30 [-0.20, +0.80] |
| practice-binary | Silent | +1.20 [-0.50, +3.00] | +0.10 [+0.00, +0.30] |
| control-parent | Ironclad | +1.40 [-1.30, +4.20] | +0.10 [-0.60, +0.80] |
| control-parent | Silent | +0.80 [-1.50, +3.00] | +0.10 [-0.20, +0.40] |
| full-parent | Ironclad | +1.30 [-1.50, +4.20] | -0.20 [-0.90, +0.50] |
| full-parent | Silent | +0.20 [-2.10, +2.50] | -0.10 [-0.30, +0.00] |
| local-control | Ironclad | -0.60 [-3.40, +2.10] | +0.30 [-0.50, +1.10] |
| local-control | Silent | -2.40 [-4.60, -0.10] | -0.10 [-0.40, +0.20] |
| full-local | Ironclad | +0.50 [-2.00, +2.90] | -0.60 [-1.40, +0.20] |
| full-local | Silent | +1.80 [-0.40, +3.90] | -0.10 [-0.30, +0.00] |
| full-control | Ironclad | -0.10 [-3.00, +2.80] | -0.30 [-1.00, +0.40] |
| full-control | Silent | -0.60 [-3.10, +1.90] | -0.20 [-0.50, +0.00] |
| full-off | Ironclad | +1.70 [-1.10, +4.50] | +0.20 [-0.40, +0.80] |
| full-off | Silent | +1.80 [-0.10, +3.70] | +0.00 [+0.00, +0.00] |
| boost-full | Ironclad | +0.20 [-1.80, +2.20] | +0.40 [-0.30, +1.10] |
| boost-full | Silent | +1.20 [-0.20, +2.60] | +0.00 [+0.00, +0.00] |
| full-full_net | Ironclad | +18.20 [+15.60, +20.80] | +0.50 [+0.10, +1.00] |
| full-full_net | Silent | +10.30 [+8.40, +12.30] | +0.00 [+0.00, +0.00] |
| full_net-local_net | Ironclad | -0.20 [-1.30, +1.00] | +0.00 [+0.00, +0.00] |
| full_net-local_net | Silent | -0.20 [-0.80, +0.30] | +0.00 [+0.00, +0.00] |
| saving-full | Ironclad | +4.70 [+1.60, +7.90] | +0.50 [-0.20, +1.30] |
| saving-full | Silent | +0.80 [-1.60, +3.10] | +0.20 [+0.00, +0.50] |
| saving-extra | Ironclad | +1.20 [-1.50, +3.80] | -0.20 [-1.10, +0.80] |
| saving-extra | Silent | -0.10 [-2.40, +2.00] | +0.00 [-0.40, +0.40] |

## Conditional continuations

The [held trajectories](spirejoy/results/graph110-hold.json) come from 12 separate openings per hero. Prefix selection favors deep runs, so this measures play from reached states. For each available point the policy gets five streams. The draft restart can lead to a different encounter. First and late refer to decisions in the same battle. Clear3 counts three consecutive clears from that point or a completed victory. Intervals are clustered by opening. The [reward audit](spirejoy/results/graph110-conflict.json) checks how often losing that battle yields a larger terminal reward.

| Hero | Start | Metric | Openings | Trials | Parent | Control | Local | Full | Full − Local | Δ net |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | draft | clear1 | 11 | 55 | 9.1% | 10.9% | 10.9% | 10.9% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Ironclad | draft | clear3 | 11 | 55 | 0.0% | 1.8% | 3.6% | 1.8% | -1.82 [-5.45, +0.00] | +0.00 [+0.00, +0.00] |
| Ironclad | first | clear1 | 11 | 55 | 0.0% | 1.8% | 1.8% | 1.8% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Ironclad | first | clear3 | 11 | 55 | 0.0% | 1.8% | 1.8% | 1.8% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Ironclad | late | clear1 | 11 | 55 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Ironclad | late | clear3 | 11 | 55 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Silent | draft | clear1 | 12 | 60 | 10.0% | 10.0% | 11.7% | 11.7% | +0.00 [+0.00, +0.00] | +1.67 [+0.00, +5.00] |
| Silent | draft | clear3 | 12 | 60 | 3.3% | 1.7% | 1.7% | 1.7% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Silent | first | clear1 | 12 | 60 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Silent | first | clear3 | 12 | 60 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Silent | late | clear1 | 12 | 60 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Silent | late | clear3 | 12 | 60 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

## Offer-conditioned choices

Percentages divide selections by offers. Skip uses all reward menus. The [community aggregate](spirejoy/V8_FORK_RESULTS.md) is descriptive. [Later use and support](spirejoy/results/graph110-choices.json) depend on how long the policy survived. The graph can change a draft without teaching the network to reproduce that ranking unaided.

| Card | Community | binary | practice | parent | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 32.6% (62/190) | 48.5% (114/235) | 51.0% (130/255) | 58.0% (142/245) | 48.3% (115/238) | 52.8% (130/246) | 45.2% (104/230) | 56.4% (141/250) |
| Juggling | 11.1% | 22.6% (44/195) | 17.7% (41/231) | 17.7% (41/231) | 17.9% (44/246) | 19.5% (44/226) | 20.0% (44/220) | 19.4% (46/237) | 23.3% (54/232) |
| Stoke | 49.7% | 15.0% (3/20) | 14.3% (5/35) | 29.2% (14/48) | 24.4% (11/45) | 20.8% (11/53) | 28.6% (14/49) | 32.7% (16/49) | 17.3% (9/52) |
| Thrash | 39.7% | 13.6% (3/22) | 22.9% (8/35) | 19.6% (9/46) | 13.6% (6/44) | 23.8% (10/42) | 10.0% (4/40) | 40.5% (17/42) | 9.8% (4/41) |
| Ironclad skip | — | 23.5% (1481/6305) | 8.5% (616/7289) | 7.2% (577/7983) | 3.9% (319/8123) | 5.2% (420/8011) | 5.4% (431/8015) | 5.1% (405/7873) | 5.5% (442/8098) |
| Acrobatics | 45.0% | 32.5% (54/166) | 53.0% (97/183) | 57.4% (113/197) | 59.7% (123/206) | 48.8% (99/203) | 55.0% (110/200) | 39.0% (73/187) | 54.4% (106/195) |
| Adrenaline | 76.0% | 26.3% (5/19) | 63.6% (14/22) | 36.7% (11/30) | 63.0% (17/27) | 60.0% (18/30) | 43.6% (17/39) | 45.5% (15/33) | 40.0% (14/35) |
| Corrosive Wave | 13.0% | 33.3% (4/12) | 63.2% (12/19) | 62.5% (15/24) | 50.0% (18/36) | 51.9% (14/27) | 50.0% (15/30) | 38.5% (10/26) | 51.2% (21/41) |
| Envenom | 28.1% | 63.6% (7/11) | 42.9% (6/14) | 38.7% (12/31) | 47.8% (11/23) | 59.3% (16/27) | 46.2% (12/26) | 50.0% (9/18) | 50.0% (14/28) |
| Grand Finale | 3.7% | 12.5% (2/16) | 34.8% (8/23) | 29.0% (9/31) | 11.9% (5/42) | 18.5% (5/27) | 20.8% (5/24) | 21.7% (5/23) | 33.3% (9/27) |
| Master Planner | 15.2% | 31.2% (5/16) | 31.8% (7/22) | 33.3% (10/30) | 46.2% (12/26) | 36.1% (13/36) | 31.0% (9/29) | 26.5% (9/34) | 47.4% (18/38) |
| Prepared | 37.7% | 32.3% (163/504) | 56.8% (318/560) | 56.3% (332/590) | 62.7% (394/628) | 57.5% (350/609) | 52.0% (326/627) | 45.9% (280/610) | 51.7% (326/631) |
| Silent skip | — | 24.0% (1357/5660) | 5.4% (333/6122) | 5.1% (350/6801) | 3.6% (248/6805) | 5.1% (340/6691) | 5.4% (368/6815) | 5.7% (383/6667) | 5.9% (406/6908) |

### What the graph changes on identical menus

[Fixed-state attribution](spirejoy/results/graph110-graph.json) switches the focal card and its rivals on in both orders and averages their marginal changes. The two contributions in percentage points sum to the change from Off to On before rounding. The other policy settings and skip mass remain fixed. Counts refer to menus actually seen by Full.

| Card | Menus | Zero bias | Higher rival | Mass fell | Off | Own Δ | Rivals Δ | On | 4× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 246 | 86 | 58 | 50 | 40.3% | +33.51 | -18.47 | 55.3% | 55.1% |
| Juggling | 220 | 120 | 92 | 92 | 20.6% | +14.42 | -13.68 | 21.4% | 25.3% |
| Stoke | 49 | 28 | 34 | 30 | 28.7% | +14.73 | -20.40 | 23.0% | 18.0% |
| Thrash | 40 | 27 | 34 | 33 | 34.9% | +6.16 | -28.98 | 12.1% | 8.0% |
| Acrobatics | 200 | 82 | 48 | 42 | 39.8% | +27.19 | -14.26 | 52.8% | 52.7% |
| Adrenaline | 39 | 20 | 16 | 16 | 51.7% | +22.44 | -26.70 | 47.5% | 43.9% |
| Corrosive Wave | 30 | 10 | 7 | 7 | 32.7% | +36.03 | -22.33 | 46.4% | 48.7% |
| Envenom | 26 | 4 | 7 | 6 | 17.9% | +43.99 | -19.71 | 42.2% | 43.7% |
| Grand Finale | 24 | 10 | 13 | 13 | 25.4% | +9.36 | -14.54 | 20.2% | 25.0% |
| Master Planner | 29 | 8 | 7 | 7 | 20.1% | +33.77 | -16.27 | 37.6% | 46.2% |
| Prepared | 627 | 332 | 177 | 166 | 48.0% | +20.17 | -15.38 | 52.8% | 50.2% |

## Reproduction

Run from `spirejoy/` in the prepared workspace. Public files contain code and aggregate results. A complete replication needs the local simulator, feature tables, archived self-play, self-trained parent checkpoints and held diagnostic panels. Training expects fresh output directories. The Apple Silicon offline package includes the frozen policies, simulator and instructions in START.md. It leaves the live advisor unchanged.

~~~sh
mkdir -p runs/g110
uv run --locked python g110_bank.py 6
uv run --locked python g110_deep.py train 6
uv run --locked python g110_deep.py hold 4
uv run --locked --with torch python g110_plan.py 8
uv run --locked --with torch python g110_recheck.py 2
for arm in control local full
do
  uv run --locked --with torch python g110_train.py "$arm" 4
done
uv run --locked --with torch python g110_proof.py
uv run --locked --with torch python g110_audit.py 2
uv run --locked python g110_hold.py 4
uv run --locked python g110_conflict.py
uv run --locked python g110_earlier.py 3
uv run --locked python g110_eval.py 4 binary practice parent parent_net
uv run --locked python g110_eval.py 4 control control_net stock local local_net extra
uv run --locked python g110_eval.py 6 full full_net off boost saving
for arm in control local full
do
  uv run --locked python g110_receipts.py "$arm" 3
done
uv run --locked --with torch python g110_stages.py 3
uv run --locked --with torch python g110_report.py
uv run --locked python g110_graph.py
uv run --locked python g110_repeat.py 5
uv run --locked --with torch python g110_release.py
~~~
