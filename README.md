# SpireJoy · Scratch 124

**Offline research model.** Two shared-encoder Transformer towers learn to build decks and play fights for Ironclad and Silent. A directed knowledge graph changes relative card probabilities. A separate rule model scores the combat log at the end of the run.

The primary policy won **0 of 1,000** independent A10 starts per hero. The fraction of enjoyable wins among victories is undefined. The proxy has no human calibration. The current candidate has not been installed in the live advisor.

[Detailed report](spirejoy/GRAPH124.md) · [Training design](spirejoy/GRAPH124_PLAN.md) · [Full evaluation](spirejoy/results/graph124.json) · [Sampling audit](spirejoy/results/graph124-audit.json)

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
              [A] [B] [C] [Skip]             [Act 2 fight 3 or 4]
              Each legal option                 │
                 │                           8 autonomous continuations
              3 paired continuations         Include all multi-option steps
                 │                              │
              Run finished → rule JoyRM + observed outcomes
                 │                              │
              KL(target || policy)           Clipped PPO + KL(old || new)
              72 Adam steps                  2 epochs, 604 Adam steps

 TERMINAL     [Fight 1] ... [Fight n]  →  Output / Links / Draw / Reuse
              JoyRM at the end of a run →  J (mean), K (best four per act),
                                            L (last four per act), W (win)
              Shared layers, navigation, graph and rule model stay fixed.
~~~

Each bracket represents one token. Self-attention projects the same hidden states into queries, keys and values. The two heads score legal actions, including skip. The graph changes relative card scores at fixed take probability. The simulator uses v0.111.0 and the graph uses v0.115.0. Missing edges receive no bonus.

## Training

**Scratch controls.** The shared policy descends from [random initialization](spirejoy/results/graph103-origin.json), with no pretrained author policy. The binary control receives only the win indicator $W$ over 128 batches. The two-stage control (practice) receives $J/2$ over batches 1–64 and $(J+W)/2$ over batches 65–128. Both controls are evaluated from saved scratch weights. The first 64 batches had no full wins in 2,048 runs or 4,357 branches. [The timing control](spirejoy/results/graph115-start.json) reached identical parameters with the win term enabled from batch one. [The optimizer audit](spirejoy/results/graph124-lineage.json) shows that matched batch counts mask different learning budgets. Binary made 0 and 14 primary optimizer steps in the two halves. Practice made 128 and 128, with replay and ordering terms in the second half plus 3,072 separate search distillation steps. Training-time search also differed. This measures the full training recipe. The first-stage timing comparison cannot establish a benefit from delaying the win term.

**Terminal reward.** The [scorer](spirejoy/joyrm/settled30.py) measures productive output, resource links, draw, and reuse. $J$ is the average fight score. $K$ sums the four highest cleared fight scores per act and divides by 12. $L$ sums the last four observed scores per act with zero credit for failed fights and empty slots, also divided by 12. The win term is identical in the two additional fits.

$$
J_b=0.35B_b+0.30C_b+0.20F_b+0.15E_b
$$
$$
R_{\rm standard}=(W+0.90K+0.10J)/2,\qquad
R_{\rm joint}=(W+0.60K+0.40L)/2
$$

**Controlled updates.** The parent is the project's self-trained two-stage policy with further search, navigation and paired-action training. Both terminal conditions start from the same parent and use the same trajectories. All labels come from simulation. The reward contains no named cards, human choices, graph agreement, remaining HP, deck-size targets or skip incentives.

**Build.** Choose the last eligible reward menu preceding the selected fight. Sweep all 582 actions across 144 menus and run three paired continuations per option. Utility combines the next fight (50%), a three-fight window (25%) and terminal reward (25%). Train the private build block by minimizing $D_{\rm KL}(q'\parallel\pi)$ for 72 steps. The target tilts the old policy toward actions with consistent advantages and redistributes up to 25% of the mass by positive median advantage. The holdout contains 121 separate menus.

**Combat.** Start at fight three or four in Act 2. Sample eight continuations for each of 144 entries. Use 28,990 multi-option decisions over two epochs. For a fight clear $c_i$, compare its return with the other seven samples. Apply the same search offset and temperature 0.30 at sampling and loss recomputation.

$$
Y_i=0.5R_i+0.25c_i(1+J_{b,i}),\qquad A_i=Y_i-\frac{1}{7}\sum_{k\ne i}Y_k
$$

$$
L=\mathbb E[-\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)+0.05D_{\rm KL}(\pi_{\rm old}\parallel\pi_\theta)]
$$

The joint policy combines independently updated build and combat blocks. The shared encoder and navigation module remain fixed in these updates. Single-tower controls swap just one block. Off and boost change only the inference graph coefficient to zero or four times the normal setting.

## Evaluation

All nine configurations use the same 1,000 new opening seeds per hero. A proxy joy win requires a full win and a run mean of at least 0.70. Exit size includes losses. Intervals use 3,000 paired bootstrap draws over openings.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 89 | 1 | 0 | 0.0% | 0.0% | — | 0.1900 | 16.8 | 0 |
| binary | Silent | 32 | 0 | 0 | 0.0% | 0.0% | — | 0.2141 | 18.1 | 0 |
| practice | Ironclad | 164 | 8 | 0 | 0.0% | 0.0% | — | 0.2289 | 19.2 | 0 |
| practice | Silent | 77 | 2 | 0 | 0.0% | 0.0% | — | 0.2797 | 19.9 | 0 |
| parent | Ironclad | 263 | 12 | 0 | 0.0% | 0.0% | — | 0.2436 | 20.3 | 0 |
| parent | Silent | 151 | 4 | 0 | 0.0% | 0.0% | — | 0.2825 | 20.8 | 0 |
| build_only | Ironclad | 235 | 12 | 0 | 0.0% | 0.0% | — | 0.2361 | 19.8 | 0 |
| build_only | Silent | 167 | 1 | 0 | 0.0% | 0.0% | — | 0.2820 | 20.8 | 0 |
| combat_only | Ironclad | 255 | 8 | 0 | 0.0% | 0.0% | — | 0.2419 | 20.4 | 0 |
| combat_only | Silent | 161 | 4 | 0 | 0.0% | 0.0% | — | 0.2836 | 20.8 | 0 |
| standard | Ironclad | 229 | 8 | 0 | 0.0% | 0.0% | — | 0.2349 | 19.8 | 0 |
| standard | Silent | 156 | 0 | 0 | 0.0% | 0.0% | — | 0.2819 | 20.7 | 0 |
| joint | Ironclad | 229 | 9 | 0 | 0.0% | 0.0% | — | 0.2354 | 19.8 | 0 |
| joint | Silent | 161 | 1 | 0 | 0.0% | 0.0% | — | 0.2827 | 20.8 | 0 |
| off | Ironclad | 214 | 1 | 0 | 0.0% | 0.0% | — | 0.2310 | 19.6 | 0 |
| off | Silent | 153 | 2 | 0 | 0.0% | 0.0% | — | 0.2835 | 20.7 | 0 |
| boost | Ironclad | 240 | 11 | 0 | 0.0% | 0.0% | — | 0.2331 | 19.9 | 0 |
| boost | Silent | 159 | 1 | 0 | 0.0% | 0.0% | — | 0.2795 | 20.7 | 0 |

Two-stage training gained 75 Ironclad and 45 Silent Act 1 clears over binary training. Relative to the parent, the joint fit lost 34 Ironclad Act 1 clears and gained 10 Silent clears. Both heroes lost three Act 2 clears. These results do not support deployment.

### Card choices

Rates count picks per offer. The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It is used for evaluation only. Routes and survival affect which cards are offered.

| Card | Community | binary | practice | parent | standard | joint | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 35.6% (67/188) | 50.5% (107/212) | 52.1% (124/238) | 44.4% (107/241) | 43.6% (105/241) | 26.1% (58/222) | 47.2% (116/246) |
| Juggling | 11.1% | 22.3% (47/211) | 19.9% (46/231) | 23.7% (59/249) | 23.3% (60/257) | 23.3% (60/258) | 18.8% (43/229) | 27.5% (70/255) |
| Stoke | 49.7% | 13.8% (4/29) | 28.9% (11/38) | 24.6% (15/61) | 14.6% (7/48) | 16.0% (8/50) | 24.1% (13/54) | 18.2% (10/55) |
| Thrash | 39.7% | 25.0% (7/28) | 29.7% (11/37) | 23.1% (15/65) | 34.0% (18/53) | 28.8% (15/52) | 51.1% (23/45) | 22.7% (10/44) |
| Ironclad skip | — | 24.7% (1627/6580) | 8.3% (639/7678) | 6.2% (528/8552) | 9.9% (812/8228) | 9.9% (819/8233) | 9.8% (797/8101) | 10.0% (840/8362) |
| Acrobatics | 45.0% | 32.0% (56/175) | 48.7% (92/189) | 44.7% (92/206) | 47.3% (96/203) | 46.0% (93/202) | 31.2% (58/186) | 50.5% (97/192) |
| Adrenaline | 76.0% | 27.3% (6/22) | 46.7% (14/30) | 41.3% (19/46) | 41.5% (17/41) | 41.9% (18/43) | 48.9% (23/47) | 38.8% (19/49) |
| Corrosive Wave | 13.0% | 50.0% (9/18) | 54.8% (17/31) | 31.4% (11/35) | 34.3% (12/35) | 34.3% (12/35) | 28.6% (10/35) | 39.5% (15/38) |
| Envenom | 28.1% | 47.8% (11/23) | 47.8% (11/23) | 46.2% (18/39) | 36.7% (18/49) | 36.7% (18/49) | 25.0% (11/44) | 42.0% (21/50) |
| Grand Finale | 3.7% | 15.0% (3/20) | 5.7% (2/35) | 18.5% (5/27) | 20.5% (8/39) | 20.0% (8/40) | 31.6% (12/38) | 22.0% (11/50) |
| Master Planner | 15.2% | 18.8% (3/16) | 20.0% (6/30) | 21.6% (8/37) | 40.5% (17/42) | 37.8% (17/45) | 35.3% (12/34) | 37.5% (18/48) |
| Prepared | 37.7% | 34.9% (167/478) | 58.3% (312/535) | 50.9% (313/615) | 47.2% (291/616) | 47.4% (294/620) | 38.3% (243/635) | 47.3% (292/617) |
| Silent skip | — | 24.7% (1427/5770) | 6.6% (430/6470) | 8.5% (630/7383) | 9.5% (695/7306) | 9.6% (709/7348) | 9.2% (675/7347) | 9.3% (680/7284) |

| Hero | Policy | Act 1 skips | Act 2 skips | Act 3 skips |
| --- | --- | --- | --- | --- |
| Ironclad | binary | 24.7% (1529/6180) | 24.4% (96/393) | 28.6% (2/7) |
| Ironclad | practice | 7.8% (539/6880) | 12.6% (96/763) | 11.4% (4/35) |
| Ironclad | parent | 6.0% (439/7283) | 7.0% (85/1212) | 7.0% (4/57) |
| Ironclad | standard | 9.8% (695/7122) | 10.4% (111/1070) | 16.7% (6/36) |
| Ironclad | joint | 9.7% (693/7120) | 11.2% (120/1071) | 14.3% (6/42) |
| Silent | binary | 24.8% (1398/5626) | 20.1% (29/144) | — (0/0) |
| Silent | practice | 6.6% (403/6125) | 7.9% (27/340) | 0.0% (0/5) |
| Silent | parent | 8.3% (559/6699) | 10.2% (67/658) | 15.4% (4/26) |
| Silent | standard | 9.3% (619/6643) | 11.5% (76/663) | — (0/0) |
| Silent | joint | 9.4% (627/6651) | 11.9% (82/690) | 0.0% (0/7) |

Master Planner was drafted in 17 joint runs. In all 17 it appeared in a playable multi-action menu, but it was played in only three, including one automatic play. Grand Finale was drafted in eight runs, appeared in such a menu in three, and was played in all three. These are different points of failure. See the [opportunity counts](spirejoy/results/graph124-opportunity.json).

A [post hoc intervention](spirejoy/results/graph124-hands.json) tested all legal first actions at the first playable multi-action hand for each of three cards. Each action had eight paired policy continuations. Across 17 Master Planner starts, playing immediately versus taking the highest-ranked alternative won the encounter in 115 versus 111 of 136 rollouts. Three consecutive wins fell to 72 versus 90. In one selected state, [32 additional continuations per action](spirejoy/results/graph124-repeat.json) gave immediate play 18 wins versus zero for the top alternative. [Event checks](spirejoy/results/graph124-effect.json) found no marked autoplay on the immediate-play arm. A change in the first action tests timing under the current policy. It cannot isolate the card effect or establish that the policy can execute the full engine.

### Does the network retain graph information?

Switching the graph off changed the top choice on 66 of 121 fixed menus. For a separate test, we varied the graph only during the final 72 build updates. With the graph off at evaluation, normal training changed 11 top choices versus the zero-weight refit. Fourfold training changed 26. The data do not establish consistent improvement or opposition. The training samples and continuation policy are shared and the common parent already has graph exposure.

| Hero | Training graph | Top flips with graph off | Mean TV | Δ utility ×100 | Along graph ×100 | Opposite |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 1× vs 0 | 7/80 | 4.0% | -0.101 [-0.190, -0.021] | -1.158 [-4.548, +2.091] | 51.8% |
| Ironclad | 4× vs 0 | 16/80 | 12.4% | -0.169 [-0.460, +0.169] | +3.523 [-8.331, +15.072] | 46.5% |
| Silent | 1× vs 0 | 4/41 | 3.4% | -0.036 [-0.184, +0.099] | +0.136 [-3.776, +4.218] | 55.3% |
| Silent | 4× vs 0 | 10/41 | 14.6% | +0.026 [-0.604, +0.575] | +6.898 [-9.596, +23.574] | 45.6% |

The shift measures how much the graph-free log odds move in the direction favored by the graph. Utility is measured by replacing a single pick and resuming the parent policy. The table reports scaled estimates and 95% intervals.

### Reward diagnostics

The local fight terms account for most of the initial policy signal when projected onto the sampled-logit gradient. The last-four factor contributes only 2.3% for Ironclad and 1.4% for Silent. No full victory occurred in these 1,152 training continuations.

| Hero | Actions | Cosine | Shift | Fight terms | K | L | W | Mixed mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 11807 | 0.999752 | 2.2% | 93.1% | 4.6% | 2.3% | 0.0% | 93.8% |
| Silent | 17183 | 0.999910 | 1.4% | 95.8% | 2.8% | 1.4% | 0.0% | 96.7% |

On a fixed subsample of 256 evaluation games, the last-four reward fell on 83 of 733 eligible fight clears. A [score-only check](spirejoy/results/graph124-streak.json) retains the best contiguous window seen so far. This prevents all such declines by construction but leaves 63 clears flat. These alternate scores have not been used to train a policy.

## Reproduction

Run from the spirejoy directory with the local roll122 and roll122salt simulator builds, graph, scratch checkpoints and prior self-play caches. Start with a fresh experiment directory. Git contains source and aggregate results. The Apple Silicon inference bundle and raw training caches stay local.

~~~sh
uv run --locked python g124_entries.py 4
uv run --locked python g124_collect.py 4
uv run --locked python g124_bank.py 4 train hold
uv run --locked --with torch python g124_train.py
uv run --locked python g124_play.py 4
uv run --locked python g124_hold.py 4
uv run --locked python g124_receipts.py 4 parent standard joint
uv run --locked python g124_tail.py
uv run --locked python g124_opportunity.py 4
uv run --locked python audit124_hand.py 3
uv run --locked python audit124_repeat.py
uv run --locked python audit124_effect.py
uv run --locked python g124_streak.py 3
for step in lineage audit credit graphfit transfer learning cases search report release
do
  uv run --locked --with torch python "g124_${step}.py"
done
~~~
