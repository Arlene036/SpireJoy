# SpireJoy · Scratch 118

A joint Ironclad and Silent policy learns to draft and fight using self-play, a directed knowledge graph and a separate rule-based reward model. This study asks whether predicting the next three fights helps the agent choose cards that still pay off later.

**A10 result.** The joint policy cleared Act 1 in 251 Ironclad and 128 Silent runs out of 1,000 each. Only 13 Ironclad and 2 Silent runs cleared Act 2. The extra draft steps lowered mean rule scores from 0.2447 to 0.2381 for Ironclad and from 0.2843 to 0.2788 for Silent. Neither hero completed a full run. Joy wins per start were 0%. Joy wins per victory are undefined. This is an offline research model. The live advisor is unchanged.

[Chinese technical report](spirejoy/GRAPH118.md) · [Study plan](spirejoy/GRAPH118_PLAN.md) · [Training audit](spirejoy/results/graph118-training.json) · [Runs](spirejoy/results/graph118.json) · [Drafts](spirejoy/results/graph118-choices.json) · [Independent menus](spirejoy/results/graph118-effects.json) · [Tower swaps](spirejoy/results/graph118-cross.json)

## Model architecture

In the input rows, each bracket represents a token. A decision goes through the shared block and the relevant tower. All queries, keys and values come from the same decision snapshot.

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

 TRAINING     PPO on paired runs and all-action forks → shared, Build, Combat
              Search distributions → shared + Combat via KL distillation
              New draft experiment → Build-specific parameters only

              [Same menu] [Card A]  [Card B]  [Card C]  [Skip]
                             ↓         ↓         ↓         ↓
                 4 fresh rollouts per legal action, frozen continuation
                     ↓ R = run return      ↓ H = next 3 fights
                   V = R (terminal) or V = (R + H)/2 (upstream, joint)
                     ↓
              Reweight parent action probabilities by centered V
                     ↓
              KL(target || Build policy)        6 steps per batch

 JOYRM        [Fight 1] ... [Fight N] → burst, links, flow, reuse
              J = mean fight score      K = top 4 cleared per act / 12
              W = full run victory

 RETURN       Batches 1–64       J / 2
              Batches 65–152     (W + J) / 2
              Batches 153–200    (W + 0.90 K + 0.10 J) / 2
 EVALUATION   Same W and J for every actor. Joy win = W and J ≥ .70
~~~

## Training and reward

The policy starts from seed 561216. The [origin check](spirejoy/results/graph103-origin.json) reproduces all 47 parameter tensors. Both heroes use the same parameters. The frozen navigation policy is also self-trained. No author policy weights, player decisions, named-card preferences or rewards for HP, deck size, skipping or graph agreement are used. The simulator, structured inputs, knowledge graph and combat search remain design priors.

The separate [rule evaluator](spirejoy/joyrm/settled30.py) scores every recorded fight, including losses. Each component is clipped to one. It counts peak effective damage in a turn divided by 60, supported resource links in adjacent turns divided by 3, effective extra draws divided by 4, and distinct supported reused instances divided by 4.

$$
j_b=.35B_b+.30L_b+.20F_b+.15E_b,\quad
J=\frac{\sum_b j_b}{\max(1,N)},\quad
K=\frac{1}{12}\sum_{\rm act}\sum_{\rm best\ four\ cleared}j_b.
$$

A full win gives $W=1$. The first 64 batches exclude victory from returns and advantages. Search can still assess fight outcomes. Fine-tuning introduces victory at batch 65. At batch 153 the return shifts towards [realized scores on cleared fights](spirejoy/joyrm/earned111.py). The evaluation threshold always uses $J$. [Replaying the initial phase](spirejoy/results/graph115-start.json) found no wins on 2,048 main runs or 4,357 branches. Adding $W$ from the beginning would have produced identical parameters and Adam state. The comparison identifies the effect of useful early feedback. It cannot identify a benefit from delaying victory itself.

**Action distribution.** The directed graph adjusts conditional card rankings, keeping the network's total take probability and all non-card probabilities fixed. Graph scores measure missing roles and available support. The training simulator is v0.111.0, the graph targets v0.115.0, and unmatched relations have no bonus. The draft temperature is 0.35 in fine-tuning and evaluation. Full evaluations use combat temperature 0.30 and a higher potion cost in the search heuristic. The raw diagnostic disables search.

**Optimization.** Paired self-play uses clipped PPO with 0.2 clipping, sibling-action ranking, policy regularization, card comparisons, matched combat outcomes and relative stop ordering. Search distillation uses the full distribution plus the conditional play distribution. Each of 24 continuation batches adds six Build-only steps after joint and combat updates. The [implementation](spirejoy/g118_train.py) uses Adam at 0.0005, gradient norm limit 0.5 and 32 offers per step balanced by hero and act.

Every legal draft action at a sampled menu gets four fresh continuations under a common frozen policy. The factual stream only verifies replay. Let $H$ average $c_i(1+j_i)/2$ over the next three fights, where $c_i$ indicates a clear. Missing slots after defeat score zero. An early full win uses available slots. All rewards settle after play. For joint training $V$ averages $(R+H)/2$ by action, $s$ is the root mean within-menu variance on training menus, and $p_0$ is the parent distribution including the graph.

$$
d_a=\operatorname{clip}((V_a-\bar V)/s,-2,2),\quad
q_a=.20p_{0a}+.80\frac{p_{0a}e^{d_a}}{\sum_b p_{0b}e^{d_b}},\qquad
L_{\rm draft}=\mathbb E_m D_{\rm KL}(q_m\Vert\pi_\theta(\cdot\mid m)).
$$

Binary, practice and bridge compare win only, two stages and win first then mixed at 128 batches. Parent is the staged run at 176 batches. Terminal and upstream make only 144 Build updates from parent with terminal and mixed targets respectively. Imitate and joint use the same paired starts, PPO and combat budgets through batch 200. Joint adds the 144 Build updates. Build-only and combat-only swap one exported tower at inference between parent and joint. Off and boost use graph weights 0 and 4 on the joint model.

## Results

Each configuration uses the same four blocks of 250 starts per hero. Exit size includes defeats. Missing ratios have a zero denominator. The 128-batch cohort has its own navigation and duplicate-card feature settings. The later arms use fixed navigation and the corrected copy count. Compare within each cohort. Differences below use 3,000 paired bootstrap resamples of the openings with 95% intervals. They do not capture independent training seeds or adjust for multiple testing.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 80 | 3 | 0 | 0.0% | 0.0% | — | 0.1906 | 16.9 | 0 |
| binary | Silent | 44 | 2 | 0 | 0.0% | 0.0% | — | 0.2143 | 18.4 | 0 |
| practice | Ironclad | 172 | 8 | 0 | 0.0% | 0.0% | — | 0.2313 | 19.2 | 0 |
| practice | Silent | 73 | 0 | 0 | 0.0% | 0.0% | — | 0.2730 | 19.9 | 0 |
| bridge | Ironclad | 130 | 3 | 0 | 0.0% | 0.0% | — | 0.2048 | 17.6 | 0 |
| bridge | Silent | 50 | 0 | 0 | 0.0% | 0.0% | — | 0.2296 | 18.5 | 0 |
| parent | Ironclad | 248 | 9 | 0 | 0.0% | 0.0% | — | 0.2432 | 20.8 | 1 |
| parent | Silent | 118 | 2 | 0 | 0.0% | 0.0% | — | 0.2823 | 20.8 | 0 |
| terminal | Ironclad | 256 | 15 | 0 | 0.0% | 0.0% | — | 0.2464 | 20.9 | 0 |
| terminal | Silent | 123 | 0 | 0 | 0.0% | 0.0% | — | 0.2882 | 20.8 | 0 |
| upstream | Ironclad | 262 | 19 | 0 | 0.0% | 0.0% | — | 0.2454 | 20.9 | 1 |
| upstream | Silent | 125 | 1 | 0 | 0.0% | 0.0% | — | 0.2857 | 20.7 | 0 |
| imitate | Ironclad | 246 | 14 | 0 | 0.0% | 0.0% | — | 0.2447 | 20.7 | 1 |
| imitate | Silent | 127 | 1 | 0 | 0.0% | 0.0% | — | 0.2843 | 20.9 | 0 |
| joint | Ironclad | 251 | 13 | 0 | 0.0% | 0.0% | — | 0.2381 | 20.4 | 0 |
| joint | Silent | 128 | 2 | 0 | 0.0% | 0.0% | — | 0.2788 | 20.7 | 0 |
| build_only | Ironclad | 233 | 13 | 0 | 0.0% | 0.0% | — | 0.2415 | 20.4 | 1 |
| build_only | Silent | 120 | 1 | 0 | 0.0% | 0.0% | — | 0.2795 | 20.6 | 0 |
| combat_only | Ironclad | 254 | 12 | 0 | 0.0% | 0.0% | — | 0.2432 | 20.6 | 0 |
| combat_only | Silent | 139 | 1 | 0 | 0.0% | 0.0% | — | 0.2812 | 20.9 | 0 |
| off | Ironclad | 197 | 6 | 0 | 0.0% | 0.0% | — | 0.2333 | 19.9 | 0 |
| off | Silent | 131 | 1 | 0 | 0.0% | 0.0% | — | 0.2716 | 20.6 | 0 |
| boost | Ironclad | 253 | 8 | 0 | 0.0% | 0.0% | — | 0.2371 | 20.4 | 0 |
| boost | Silent | 150 | 2 | 0 | 0.0% | 0.0% | — | 0.2784 | 20.8 | 0 |
| raw | Ironclad | 56 | 2 | 0 | 0.0% | 0.0% | — | 0.1942 | 17.8 | 0 |
| raw | Silent | 24 | 0 | 0 | 0.0% | 0.0% | — | 0.2392 | 19.0 | 0 |

| Contrast | Hero | Act 1 pp | Act 2 pp | J × 100 |
| --- | --- | --- | --- | --- |
| practice-binary | Ironclad | +9.20 [+6.50, +12.00] | +0.50 [-0.10, +1.10] | +4.08 [+3.45, +4.73] |
| practice-binary | Silent | +2.90 [+1.00, +4.90] | -0.20 [-0.50, +0.00] | +5.87 [+5.19, +6.54] |
| practice-bridge | Ironclad | +4.20 [+1.50, +7.00] | +0.50 [-0.10, +1.20] | +2.65 [+2.08, +3.23] |
| practice-bridge | Silent | +2.30 [+0.40, +4.30] | +0.00 [+0.00, +0.00] | +4.34 [+3.71, +4.97] |
| terminal-parent | Ironclad | +0.80 [-1.50, +3.00] | +0.60 [-0.10, +1.30] | +0.32 [-0.06, +0.71] |
| terminal-parent | Silent | +0.50 [-1.40, +2.30] | -0.20 [-0.50, +0.00] | +0.59 [+0.20, +0.98] |
| upstream-parent | Ironclad | +1.40 [-0.70, +3.60] | +1.00 [+0.10, +1.90] | +0.21 [-0.13, +0.58] |
| upstream-parent | Silent | +0.70 [-1.10, +2.50] | -0.10 [-0.40, +0.20] | +0.34 [-0.04, +0.70] |
| upstream-terminal | Ironclad | +0.60 [-1.30, +2.60] | +0.40 [-0.50, +1.30] | -0.11 [-0.43, +0.23] |
| upstream-terminal | Silent | +0.20 [-1.40, +1.90] | +0.10 [+0.00, +0.30] | -0.25 [-0.59, +0.09] |
| joint-imitate | Ironclad | +0.50 [-2.50, +3.70] | -0.10 [-1.00, +0.80] | -0.66 [-1.16, -0.16] |
| joint-imitate | Silent | +0.10 [-2.40, +2.60] | +0.10 [-0.20, +0.50] | -0.55 [-1.09, -0.00] |
| joint-parent | Ironclad | +0.30 [-2.90, +3.60] | +0.40 [-0.40, +1.30] | -0.51 [-1.04, +0.04] |
| joint-parent | Silent | +1.00 [-1.50, +3.40] | +0.00 [-0.40, +0.40] | -0.36 [-0.93, +0.19] |
| joint-upstream | Ironclad | -1.10 [-4.30, +2.20] | -0.60 [-1.70, +0.40] | -0.73 [-1.29, -0.15] |
| joint-upstream | Silent | +0.30 [-2.10, +2.70] | +0.10 [+0.00, +0.30] | -0.69 [-1.27, -0.12] |
| joint-off | Ironclad | +5.40 [+2.50, +8.40] | +0.70 [-0.10, +1.60] | +0.47 [+0.04, +0.94] |
| joint-off | Silent | -0.30 [-2.70, +2.10] | +0.10 [+0.00, +0.30] | +0.72 [+0.27, +1.16] |
| boost-joint | Ironclad | +0.20 [-2.00, +2.40] | -0.50 [-1.30, +0.20] | -0.10 [-0.40, +0.22] |
| boost-joint | Silent | +2.20 [+0.50, +3.80] | +0.00 [-0.40, +0.40] | -0.04 [-0.32, +0.23] |
| joint-raw | Ironclad | +19.50 [+16.60, +22.50] | +1.10 [+0.40, +1.90] | +4.39 [+3.85, +4.95] |
| joint-raw | Silent | +10.40 [+8.20, +12.60] | +0.20 [+0.00, +0.50] | +3.96 [+3.34, +4.55] |
| build_only-parent | Ironclad | -1.50 [-3.80, +0.80] | +0.40 [-0.40, +1.20] | -0.17 [-0.56, +0.24] |
| build_only-parent | Silent | +0.20 [-1.70, +2.00] | -0.10 [-0.40, +0.20] | -0.29 [-0.66, +0.08] |
| combat_only-parent | Ironclad | +0.60 [-2.50, +3.80] | +0.30 [-0.50, +1.10] | +0.00 [-0.46, +0.49] |
| combat_only-parent | Silent | +2.10 [-0.30, +4.40] | -0.10 [-0.40, +0.20] | -0.12 [-0.62, +0.38] |

### Where runs end

| Hero | Model | Act 1 | ≥1 clear | ≥3 clears | Met boss | Act 2 | Normal loss | Elite loss | Boss loss | Other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 80 | 80 | 61 | 13 | 3 | 35 | 32 | 10 | 0 |
| Ironclad | practice | 172 | 172 | 148 | 20 | 8 | 75 | 77 | 12 | 0 |
| Ironclad | parent | 248 | 248 | 218 | 54 | 9 | 121 | 72 | 45 | 1 |
| Ironclad | terminal | 256 | 256 | 217 | 56 | 15 | 120 | 80 | 41 | 0 |
| Ironclad | upstream | 262 | 262 | 229 | 67 | 19 | 123 | 71 | 48 | 1 |
| Ironclad | imitate | 246 | 245 | 198 | 54 | 14 | 112 | 79 | 40 | 1 |
| Ironclad | joint | 251 | 250 | 203 | 51 | 13 | 122 | 77 | 38 | 1 |
| Ironclad | raw | 56 | 56 | 28 | 4 | 2 | 42 | 10 | 2 | 0 |
| Silent | binary | 44 | 44 | 33 | 9 | 2 | 25 | 10 | 7 | 0 |
| Silent | practice | 73 | 73 | 56 | 4 | 0 | 44 | 25 | 4 | 0 |
| Silent | parent | 118 | 118 | 86 | 13 | 2 | 66 | 39 | 11 | 0 |
| Silent | terminal | 123 | 123 | 90 | 8 | 0 | 74 | 41 | 8 | 0 |
| Silent | upstream | 125 | 125 | 92 | 10 | 1 | 72 | 43 | 9 | 0 |
| Silent | imitate | 127 | 127 | 99 | 12 | 1 | 78 | 37 | 11 | 0 |
| Silent | joint | 128 | 128 | 108 | 16 | 2 | 71 | 41 | 14 | 0 |
| Silent | raw | 24 | 24 | 11 | 0 | 0 | 18 | 6 | 0 | 0 |

A total of 199 Ironclad and 112 Silent joint runs ended against Act 2 normal or elite encounters. Nine training continuations won after restoring selected Act 3 states. These are excluded from the fresh-start win rate.

### Community and model draft rates

[Community data](spirejoy/V8_FORK_RESULTS.md) are Spire Codex v0.111.0 aggregates for 30,624 Ironclad and 25,772 Silent runs. Model rates show picks per offer. Skips use all reward menus. Survival and offer mixes differ. Community rates are descriptive only.

| Card | Community | binary | practice | parent | terminal | upstream | imitate | joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 41.4% (89/215) | 58.9% (145/246) | 51.9% (140/270) | 50.2% (139/277) | 51.3% (140/273) | 53.9% (145/269) | 46.4% (124/267) |
| Juggling | 11.1% | 24.9% (48/193) | 19.2% (44/229) | 20.5% (51/249) | 23.5% (60/255) | 20.6% (52/252) | 21.6% (50/232) | 20.6% (51/247) |
| Stoke | 49.7% | 26.9% (7/26) | 23.4% (11/47) | 16.1% (10/62) | 17.9% (12/67) | 14.8% (9/61) | 24.1% (14/58) | 28.3% (15/53) |
| Thrash | 39.7% | 9.1% (3/33) | 21.6% (8/37) | 21.6% (11/51) | 17.9% (10/56) | 11.7% (7/60) | 18.6% (11/59) | 31.8% (21/66) |
| Ironclad skip | — | 24.0% (1571/6538) | 8.4% (648/7757) | 4.6% (400/8702) | 3.8% (336/8791) | 4.8% (425/8876) | 4.1% (355/8590) | 5.2% (445/8512) |
| Acrobatics | 45.0% | 36.8% (71/193) | 55.6% (114/205) | 47.9% (115/240) | 50.0% (124/248) | 46.8% (116/248) | 49.1% (115/234) | 51.2% (126/246) |
| Adrenaline | 76.0% | 21.7% (5/23) | 38.7% (12/31) | 37.0% (10/27) | 37.1% (13/35) | 32.4% (11/34) | 41.0% (16/39) | 52.9% (18/34) |
| Corrosive Wave | 13.0% | 47.1% (8/17) | 61.5% (16/26) | 56.8% (21/37) | 52.8% (19/36) | 64.1% (25/39) | 63.0% (17/27) | 47.6% (20/42) |
| Envenom | 28.1% | 76.2% (16/21) | 44.0% (11/25) | 47.1% (16/34) | 60.5% (23/38) | 60.0% (24/40) | 39.5% (15/38) | 53.1% (17/32) |
| Grand Finale | 3.7% | 26.3% (5/19) | 23.3% (7/30) | 17.2% (5/29) | 23.4% (11/47) | 25.7% (9/35) | 19.4% (6/31) | 12.8% (5/39) |
| Master Planner | 15.2% | 13.3% (2/15) | 5.9% (1/17) | 23.5% (8/34) | 44.4% (12/27) | 36.7% (11/30) | 27.3% (9/33) | 56.2% (18/32) |
| Prepared | 37.7% | 33.8% (183/541) | 61.7% (345/559) | 56.2% (347/617) | 58.9% (368/625) | 54.5% (342/627) | 57.2% (358/626) | 53.0% (334/630) |
| Silent skip | — | 23.9% (1409/5892) | 6.8% (430/6314) | 4.9% (344/7042) | 4.7% (330/7086) | 6.7% (473/7103) | 3.9% (282/7154) | 7.1% (509/7135) |

On the joint policy's actual menus, switching the graph on changed the highest-probability action in 3,162/8,512 (37.1%) Ironclad decisions and 2,315/7,135 (32.4%) Silent decisions. The following table keeps each menu fixed and reports mean action probabilities. Among 18 runs that drafted Master Planner, 17 had at most one card matching the graph’s repeated-discard group before pickup, and only 7 played Master Planner. The count covers only this graph group.

| Card | Menus | Off | Standard | 4× |
| --- | --- | --- | --- | --- |
| BLOODLETTING | 267 | 30.2% | 50.1% | 52.5% |
| JUGGLING | 247 | 17.2% | 20.2% | 24.6% |
| STOKE | 53 | 29.6% | 24.0% | 25.9% |
| THRASH | 66 | 40.7% | 25.8% | 22.0% |
| ACROBATICS | 246 | 27.6% | 44.8% | 46.7% |
| ADRENALINE | 34 | 41.8% | 37.7% | 32.9% |
| CORROSIVE_WAVE | 42 | 27.5% | 46.1% | 50.2% |
| ENVENOM | 32 | 24.5% | 46.3% | 53.3% |
| GRAND_FINALE | 39 | 31.3% | 18.7% | 19.0% |
| MASTER_PLANNER | 32 | 22.2% | 32.3% | 37.7% |
| PREPARED | 630 | 42.0% | 53.2% | 52.1% |

### What transferred

The [split-half test](spirejoy/results/graph118-split.json) reweights actions using two independent continuations at each held menu and evaluates on the other two. It averages all six splits before resampling openings. Act 1 showed useful information in local simulations. The terminal-only Build update recovered much less on unseen menus, with Act 1 gains of +0.47 pp for Ironclad and −0.12 pp for Silent. An [eightfold replay test](spirejoy/results/graph118-curve.json) improved training fit while held divergence rose. Player decisions were excluded. The replay checks did not select a model for deployment.

| Target | Updates | Train KL | Held KL | Train gain | Held gain | Held act | Held J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| terminal | 0 | 0.1012 | 0.1267 | -0.000 | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] | -0.00 [-0.00, -0.00] |
| terminal | 144 | 0.0861 | 0.1297 | +0.061 | +0.02 [+0.00, +0.04] | +0.11 [-0.02, +0.25] | +0.03 [+0.00, +0.06] |
| terminal | 576 | 0.0558 | 0.1432 | +0.219 | +0.05 [+0.01, +0.09] | +0.25 [-0.02, +0.57] | +0.07 [+0.00, +0.17] |
| terminal | 1152 | 0.0272 | 0.1590 | +0.369 | +0.07 [+0.01, +0.14] | +0.30 [-0.11, +0.76] | +0.11 [+0.00, +0.23] |
| upstream | 0 | 0.1172 | 0.1034 | +0.000 | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] | -0.00 [-0.00, -0.00] |
| upstream | 144 | 0.1014 | 0.1067 | +0.115 | +0.01 [-0.03, +0.05] | +0.10 [-0.03, +0.23] | +0.00 [-0.03, +0.04] |
| upstream | 576 | 0.0727 | 0.1316 | +0.525 | +0.06 [-0.03, +0.14] | +0.09 [-0.15, +0.33] | +0.06 [+0.00, +0.14] |
| upstream | 1152 | 0.0350 | 0.1511 | +0.935 | +0.02 [-0.08, +0.12] | +0.09 [-0.22, +0.43] | +0.05 [-0.02, +0.14] |

Each change in this table is relative to the frozen parent, multiplied by 100. The return differs across targets. The 576 and 1,152-step checks are post-hoc diagnostics only.

| Silent | Discard turns | Draw ≥2 after | Used | Linked hit | ≥2 linked | Runs | ≥2 fights | Fights | Clears |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parent | 13276 | 1132 | 833 | 636 | 257 | 278 | 141 | 587 | 445 |
| terminal | 13576 | 1150 | 810 | 616 | 252 | 287 | 143 | 572 | 430 |
| upstream | 13540 | 1135 | 830 | 630 | 256 | 295 | 143 | 578 | 422 |
| imitate | 13259 | 1245 | 921 | 702 | 278 | 294 | 159 | 651 | 492 |
| joint | 13316 | 1118 | 805 | 595 | 228 | 275 | 132 | 544 | 410 |

The [event audit](spirejoy/g118_receipts.py) tracks extra draws following a discard, subsequent manual use of a drawn instance and links to an effective hit in the same turn. Observed order alone does not establish causality. No player ratings are inferred. The [Ironclad and Silent evidence](spirejoy/results/graph118-joint-receipts.json) includes shop removals, card use and exhaustion snapshots.

The following [post-hoc analysis](spirejoy/results/graph118-activation.json) branches over every legal action at the first multi-action opportunity to play the indicated card after a natural pickup. Each action has six fresh continuations. Differences compare playing immediately with deferring once, conditional on the policy within each group. Entries are multiplied by 100. This does not test whether the card should have been drafted.

| Model | Card | Seen | Eligible | Trials | Fight clear | Fight J | Marker etc. | Three clears |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parent | CORROSIVE_WAVE | 20 | 20 | 882 | -4.17 [-15.00, +2.50] | -1.83 [-4.70, +0.61] | +14.07 [+0.83, +29.79] | -1.59 [-8.54, +5.11] |
| parent | MASTER_PLANNER | 8 | 8 | 300 | -4.17 [-12.50, +0.00] | +1.82 [-5.66, +10.04] | +14.58 [+0.00, +39.58] | -6.25 [-12.49, -2.08] |
| imitate | CORROSIVE_WAVE | 17 | 17 | 762 | -3.92 [-11.76, +0.00] | -2.97 [-7.89, +1.93] | +11.71 [+0.98, +26.36] | +0.09 [-3.72, +3.70] |
| imitate | MASTER_PLANNER | 8 | 8 | 336 | +0.00 [-0.00, +0.00] | -2.07 [-10.57, +4.95] | +14.58 [+0.00, +33.33] | -1.90 [-24.27, +12.50] |
| joint | CORROSIVE_WAVE | 20 | 20 | 828 | -2.49 [-7.47, +0.00] | -2.25 [-4.37, -0.35] | +4.17 [-0.00, +12.50] | -6.07 [-16.66, +3.21] |
| joint | MASTER_PLANNER | 17 | 17 | 870 | -5.88 [-17.65, +0.00] | -0.33 [-3.88, +3.62] | +12.75 [+2.94, +24.51] | -6.86 [-13.74, -0.98] |

In 17 Master Planner states, immediate play increased the rate of observed effect markers by 12.75 pp but reduced the chance of three consecutive clears by 6.86 pp. These 870 simulated continuations share only 17 independent starting states. They do not justify a universal play rule.

### Inference tower swaps

Effects average over both settings of the other tower. Swapping an export includes its copy of the shared block. Interaction is the difference of differences. Reported effects use percentage points or J times 100.

| Hero | Metric | Parent | Build only | Combat only | Both | Build effect | Combat effect | Interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | act1 | 24.8% | 23.3% | 25.4% | 25.1% | -0.90 [-2.65, +0.90] | +1.20 [-1.50, +4.00] | +1.20 [-1.70, +4.00] |
| Ironclad | act2 | 0.9% | 1.3% | 1.2% | 1.3% | +0.25 [-0.30, +0.85] | +0.15 [-0.50, +0.85] | -0.30 [-1.40, +0.80] |
| Ironclad | elite_clear | 64.8% | 63.3% | 62.5% | 62.7% | -0.65 [-2.35, +1.00] | -1.45 [-3.90, +0.95] | +1.70 [-0.60, +4.00] |
| Ironclad | boss_reach | 58.6% | 57.6% | 58.0% | 57.8% | -0.60 [-2.35, +1.30] | -0.20 [-2.80, +2.35] | +0.80 [-1.70, +3.20] |
| Ironclad | complete_j | 0.2432 | 0.2415 | 0.2432 | 0.2381 | -0.34 [-0.66, -0.02] | -0.17 [-0.59, +0.25] | -0.35 [-0.80, +0.08] |
| Silent | act1 | 11.8% | 12.0% | 13.9% | 12.8% | -0.45 [-1.85, +0.90] | +1.45 [-0.60, +3.40] | -1.30 [-3.60, +1.10] |
| Silent | act2 | 0.2% | 0.1% | 0.1% | 0.2% | +0.00 [-0.20, +0.20] | +0.00 [-0.25, +0.30] | +0.20 [-0.20, +0.60] |
| Silent | elite_clear | 50.2% | 52.3% | 51.5% | 51.9% | +1.25 [-0.65, +3.20] | +0.45 [-2.30, +3.30] | -1.70 [-4.50, +1.10] |
| Silent | boss_reach | 42.8% | 43.6% | 43.8% | 43.2% | +0.10 [-1.90, +2.05] | +0.30 [-2.55, +3.10] | -1.40 [-4.40, +1.70] |
| Silent | complete_j | 0.2823 | 0.2795 | 0.2812 | 0.2788 | -0.26 [-0.56, +0.06] | -0.09 [-0.58, +0.38] | +0.05 [-0.36, +0.47] |

## Reproduction

This repository contains experiment code and aggregate results. The commands require the local simulator build, archived self-play checkpoints and corresponding prefix banks. Fresh training requires a clean experiment output directory. The Apple Silicon offline archive replays all 13 exported actors on both heroes before release.

~~~sh
cd spirejoy
uv run --locked python g118_bank.py 8 train hold
uv run --locked --with torch python g118_train.py terminal 5
uv run --locked --with torch python g118_train.py upstream 5
uv run --locked --with torch python g118_train.py joint 5
uv run --locked python g118_witness.py
uv run --locked --with torch python g118_effects.py
uv run --locked --with torch python g118_split.py
uv run --locked --with torch python g118_curve.py
uv run --locked --with torch python g118_proof.py
uv run --locked --with torch python g118_audit.py
uv run --locked python g118_play.py 8
uv run --locked python g118_receipts.py 3 parent terminal upstream imitate joint
uv run --locked python g118_activation.py 3
uv run --locked --with torch python g118_report.py
uv run --locked --with torch python g118_release.py
~~~
