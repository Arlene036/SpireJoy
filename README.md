# SpireJoy · Scratch 123

SpireJoy trains a shared two-tower Transformer for Ironclad and Silent on A10. Both towers and navigation descend from [random initialization](spirejoy/results/graph103-origin.json). A directed knowledge graph changes the ranking of offered cards, preserving the total probability of taking one. An independent rule model scores combat logs when the run ends. No author policy weights, human decisions, named card bonuses, deck size, skip or remaining health incentives enter training.

**Offline research model.** The primary policy won 0/1,000 runs per hero. The share of enjoyable wins among wins is undefined. [Detailed report and decks](spirejoy/GRAPH123.md) · [Evaluation](spirejoy/results/graph123.json) · [Paired design](spirejoy/GRAPH123_PLAN.md) · [Sampling audit](spirejoy/results/graph123-audit.json)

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

 FIT          Build 2B                       Combat 2C
              [A] [B] [C] [Skip]             [Act 2 opening fight]
              Each legal option                 │
                 │                           8 autonomous continuations
              3 paired continuations         Include all multi-option steps
                 │                              │
              Run finished → rule JoyRM + observed outcomes
                 │                              │
              KL(target || policy)           Clipped PPO + KL(old || new)
              72 Adam steps                  2 epochs, 560 Adam steps

              Shared layers, navigation, graph and rule model stay fixed.
~~~

## Training

The independent rule scorer measures capped burst output $B$, productive links $L$, extra draw $F$ and reuse $E$. $J$ averages fight scores across the run. $K$ sums up to four highest scores among cleared fights per act and divides by 12. $W$ indicates a complete win.

$$
J_b=0.35B_b+0.30L_b+0.20F_b+0.15E_b,\qquad R=(W+0.90K+0.10J)/2.
$$

**Binary** and **practice** start with the same random weights. Binary uses win-only returns for 128 batches. Practice uses $J/2$ for 64 batches, then $(J+W)/2$ through batch 128. No early rollout won. Adding the win term from the start reproduced the same initial updates, so the effect of delaying that term remains unidentified. **Parent** extends practice through batch 200, including navigation, fork supervision and joint PPO.

**Build only** trains on 192 reward menus with 777 legal options, including skip. Each has three paired continuations. Half the utility uses the next fight, one quarter the next three fights and one quarter the terminal return $R$. Fight utility is $(1+J_b)/2$ for a clear and zero otherwise. A KL loss tilts the old distribution toward actions with an advantage after subtracting half a paired standard error. Adam runs 72 steps, sampling 16 menus per character per step.

**Sequence** trains on 26,871 decisions from eight independent continuations at each of 192 verified Act 2 opening fights. Each continuation is scored at termination. With $c_i$ indicating a clear of the first fight, the advantage compares each continuation to its seven siblings.

$$
Y_i=0.5R_i+0.25c_i(1+J_{b,i}),\qquad A_i=Y_i-\frac{1}{7}\sum_{k\ne i}Y_k
$$

**Combat only** amplifies differences among clears. For at least two clears at one opening, each clear receives $A'_i=A_i+2.25(8/7)(J_{b,i}-\bar J_{b,\text{clears}})$. Other advantages stay unchanged. Both combat fits use 560 Adam updates over two epochs. Action probabilities include the recorded search offset and temperature 0.30.

$$
L=\mathbb E[-\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)+0.05D_{\rm KL}(\pi_{\rm old}\parallel\pi_\theta)]
$$

**Joint** combines the independently updated private blocks, normalization and output heads. The common encoder remains fixed in these updates. **Off** and **boost** change only the inference graph coefficient to zero and four times its usual value.

## Evaluation

The same 1,000 held-out seeds per hero are used in every arm. A proxy joy win requires a full win and $J\ge0.70$. Human enjoyment remains uncalibrated. Exit size includes losses.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 82 | 0 | 0 | 0.0% | 0.0% | — | 0.1878 | 16.8 | 0 |
| binary | Silent | 58 | 0 | 0 | 0.0% | 0.0% | — | 0.2169 | 18.6 | 0 |
| practice | Ironclad | 173 | 9 | 0 | 0.0% | 0.0% | — | 0.2322 | 19.3 | 0 |
| practice | Silent | 69 | 2 | 0 | 0.0% | 0.0% | — | 0.2759 | 19.9 | 0 |
| parent | Ironclad | 228 | 5 | 0 | 0.0% | 0.0% | — | 0.2372 | 20.1 | 0 |
| parent | Silent | 128 | 2 | 0 | 0.0% | 0.0% | — | 0.2759 | 20.7 | 0 |
| build_only | Ironclad | 248 | 11 | 0 | 0.0% | 0.0% | — | 0.2458 | 20.2 | 0 |
| build_only | Silent | 130 | 3 | 0 | 0.0% | 0.0% | — | 0.2812 | 20.7 | 0 |
| sequence | Ironclad | 242 | 4 | 0 | 0.0% | 0.0% | — | 0.2374 | 20.2 | 0 |
| sequence | Silent | 138 | 3 | 0 | 0.0% | 0.0% | — | 0.2777 | 20.8 | 0 |
| combat_only | Ironclad | 237 | 5 | 0 | 0.0% | 0.0% | — | 0.2384 | 20.3 | 0 |
| combat_only | Silent | 134 | 1 | 0 | 0.0% | 0.0% | — | 0.2771 | 20.7 | 0 |
| joint | Ironclad | 246 | 12 | 0 | 0.0% | 0.0% | — | 0.2451 | 20.3 | 0 |
| joint | Silent | 136 | 2 | 0 | 0.0% | 0.0% | — | 0.2821 | 20.7 | 0 |
| off | Ironclad | 218 | 12 | 0 | 0.0% | 0.0% | — | 0.2436 | 20.1 | 0 |
| off | Silent | 119 | 2 | 0 | 0.0% | 0.0% | — | 0.2786 | 20.6 | 0 |
| boost | Ironclad | 262 | 15 | 0 | 0.0% | 0.0% | — | 0.2419 | 20.4 | 0 |
| boost | Silent | 125 | 2 | 0 | 0.0% | 0.0% | — | 0.2790 | 20.7 | 0 |

Two-stage training produced 91 additional Act 1 clears for Ironclad and 11 for Silent relative to binary training. The primary policy added seven Ironclad Act 2 clears over parent and none for Silent. The paired 95% interval for Act 1 improvement excludes zero for Ironclad (+6.3 to +11.7 percentage points) and includes zero for Silent (−1.0 to +3.1). All 18,000 runs ended in losses.

### Draft and graph behavior

Rates count picks per offer. [Community data](spirejoy/V8_FORK_RESULTS.md) covers v0.111.0 standard solo A10, with 30,624 Ironclad and 25,772 Silent runs. These are evaluation references. Different policies encounter different menus.

| Card | Community | binary | practice | parent | joint | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 39.1% (84/215) | 52.7% (127/241) | 49.2% (125/254) | 52.4% (131/250) | 38.1% (90/236) | 54.7% (135/247) |
| Juggling | 11.1% | 21.0% (39/186) | 18.4% (41/223) | 22.0% (51/232) | 24.3% (58/239) | 17.8% (42/236) | 27.6% (67/243) |
| Stoke | 49.7% | 11.1% (3/27) | 26.8% (11/41) | 18.0% (9/50) | 22.6% (12/53) | 34.7% (17/49) | 17.3% (9/52) |
| Thrash | 39.7% | 20.7% (6/29) | 17.5% (7/40) | 12.3% (7/57) | 11.5% (7/61) | 49.0% (24/49) | 11.1% (6/54) |
| Ironclad skip | — | 24.3% (1592/6538) | 8.5% (664/7808) | 5.9% (495/8348) | 6.0% (511/8493) | 6.2% (517/8311) | 6.1% (523/8619) |
| Acrobatics | 45.0% | 32.6% (56/172) | 55.6% (110/198) | 43.3% (93/215) | 44.3% (98/221) | 26.6% (57/214) | 46.5% (105/226) |
| Adrenaline | 76.0% | 23.3% (7/30) | 52.0% (13/25) | 42.1% (16/38) | 40.0% (16/40) | 60.0% (21/35) | 44.7% (17/38) |
| Corrosive Wave | 13.0% | 34.5% (10/29) | 53.6% (15/28) | 27.3% (9/33) | 32.0% (8/25) | 16.1% (5/31) | 40.0% (10/25) |
| Envenom | 28.1% | 62.5% (15/24) | 42.3% (11/26) | 60.0% (18/30) | 50.0% (14/28) | 18.5% (5/27) | 52.2% (12/23) |
| Grand Finale | 3.7% | 31.6% (6/19) | 26.9% (7/26) | 21.9% (7/32) | 31.4% (11/35) | 27.3% (9/33) | 17.6% (6/34) |
| Master Planner | 15.2% | 30.4% (7/23) | 23.7% (9/38) | 23.8% (10/42) | 28.2% (11/39) | 15.8% (6/38) | 36.1% (13/36) |
| Prepared | 37.7% | 32.7% (168/513) | 58.2% (306/526) | 53.0% (323/610) | 50.9% (304/597) | 42.9% (248/578) | 50.8% (302/594) |
| Silent skip | — | 23.0% (1393/6067) | 6.1% (390/6363) | 7.9% (564/7143) | 8.6% (611/7127) | 8.3% (587/7084) | 8.2% (584/7149) |

At 121 held menus the graph changed 54 first choices. The network update changed five with the graph enabled and 15 with it disabled. Bare preferences often disagree with the graph. The intervals for the learning shift include zero. Each interval uses 3,000 opening-level bootstrap samples.

| Hero | Menus | Graph off flips | 4× flips | Update flips off | Update flips on | Active | Opposed | Shift ×100 | Graph Δy ×100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 71 | 30 | 10 | 8 | 4 | 69 | 42.5% | -0.812 [-8.972, +7.332] | +0.086 [-0.266, +0.416] |
| Silent | 50 | 24 | 0 | 7 | 1 | 46 | 42.8% | -4.884 [-11.320, +0.994] | -0.097 [-0.459, +0.260] |

### Generalization

At new openings, every arm cleared every first fight. Only three of 210 decisions changed their top action when the fitted combat tower faced a separate collection of second-act boss menus. Clearing an easy fight offers little feedback about survival.

| Hero | Arm | Runs | First | First three | Act 2 | Won | Fight J | Run J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent | 213 | 213 | 186 | 8 | 0 | 0.3340 | 0.3249 |
| Ironclad | sequence | 213 | 213 | 186 | 9 | 0 | 0.3309 | 0.3251 |
| Ironclad | combat_only | 213 | 213 | 185 | 11 | 0 | 0.3312 | 0.3261 |
| Ironclad | joint | 213 | 213 | 187 | 8 | 0 | 0.3312 | 0.3274 |
| Silent | parent | 150 | 150 | 122 | 5 | 0 | 0.4130 | 0.3962 |
| Silent | sequence | 150 | 150 | 121 | 1 | 0 | 0.4101 | 0.3947 |
| Silent | combat_only | 150 | 150 | 119 | 2 | 0 | 0.4145 | 0.3939 |
| Silent | joint | 150 | 150 | 120 | 2 | 0 | 0.4145 | 0.3937 |

For the primary policy, 12 of 69 runs reaching the second boss scored at least 0.70 in their final four fights. At the observed lengths, even replacing those four scores with perfect scores would leave all 69 run averages below the threshold. This is a sensitivity test on losing trajectories.

| Hero | Arm | Act 2 boss | Peak J | Last 4 ≥ .70 | One perfect | Four perfect | Eight perfect | Best four-fight bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent | 38 | 0.588 | 7 | 0 | 0 | 3 | 0.664 |
| Ironclad | joint | 53 | 0.666 | 7 | 0 | 0 | 4 | 0.699 |
| Silent | parent | 10 | 0.514 | 2 | 0 | 0 | 3 | 0.602 |
| Silent | joint | 16 | 0.560 | 5 | 0 | 0 | 3 | 0.617 |

### Reproduction

From the spirejoy directory, use the local simulator builds roll122 and roll122salt, the graph, scratch checkpoints and historical self-play caches. The repository contains code and aggregate results. Local caches and the Apple Silicon inference bundle stay out of Git. The live advisor is unchanged.

~~~sh
uv run --locked python g123_entries.py 6
uv run --locked python g123_collect.py 6
uv run --locked python g123_bank.py 6 train hold
uv run --locked --with torch python g123_train.py
uv run --locked python g123_play.py 8
uv run --locked python g123_hold.py 4
uv run --locked python g123_receipts.py 4 parent joint
uv run --locked python g123_ceiling.py 4
uv run --locked python g123_opportunity.py 4
for step in audit credit graphfit transfer late probe report release
do
  uv run --locked --with torch python "g123_${step}.py"
done
~~~
