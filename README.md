# SpireJoy · Scratch 108

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. The policy starts with random weights. It uses the project's simulator, public content features, directed graph and tactical search. No author policy weights, human choices or player ratings are used for training.

**Research checkpoint only.** Full cleared Act 2 in 5/1,000 Ironclad runs and 1/1,000 Silent runs. Matched Control cleared 8 and 1. None of the 13 configurations won on these paired starts. The fraction of joyful wins among victories is undefined. No live advisor was changed.

The combat head reduced entry-time squared error for battle survival by about 27% against a hero, act and room prior. The extra feedback showed no reliable gain in progression. Full picked Master Planner on 15 of 35 offers, drew it in all 15 runs and played it in two. Applying the graph changed the preferred action on 130 of 258 held second-act offers. The paired tests did not establish a gain in three-fight survival for either hero.

[Score feasibility](spirejoy/results/graph108-ceiling.json) depends on early battles. With twelve hypothetical battles left, even perfect scores could not lift 107 of 174 Ironclad and 35 of 93 Silent Control prefixes above the run-average threshold. This is a diagnostic scenario. The threshold is used only in evaluation.

[Research report in Chinese](spirejoy/GRAPH108.md) · [Protocol](spirejoy/GRAPH108_PLAN.md) · [Evaluation results](spirejoy/results/graph108.json) · [Card offers](spirejoy/results/graph108-choices.json) · [Combat evidence](spirejoy/results/graph108-full-receipts.json)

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
              Combat [State] after block 2C and RMSNorm
                          │
                    Linear(32 → 4)   training only
                          │
              [Clear] [Links] [Flow] [Reuse]    sigmoid outputs
                │        └────── Full ───────┘
                └─ Local and Full
              Observed − predicted → detached weights for self-play actions
              Replay KL, prediction and action losses update combat + shared layers

 INDEPENDENT  [Battle 1] ... [Battle N] → effective burst, links, flow, reuse
 RULE JOYRM   One score J after the run. No policy weights or graph input.
              Batches 1–64       J / 2
              Batches 65–152    (J + run win) / 2
~~~

Each diagram row shows representative tokens in one decision. Every option receives a logit. The two heroes share parameters. Build and combat have different final blocks. A separately fitted map and camp policy stays frozen during the final updates. The graph uses current deck relationships to change the relative probabilities of offered cards. The total chance of taking a card stays fixed when the graph is toggled at a given menu.

## Training

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:152}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g97_joint.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL. [Training code](spirejoy/g108_train.py) · [Training-state sampling](spirejoy/g106_bank.py) · [Initialization check](spirejoy/results/graph103-origin.json)

| Actor | Starting weights | Updates |
| --- | --- | --- |
| binary | Random | 128 batches of win-only terminal reward |
| practice | Same random weights | 64 batches of joy, then 64 of joy and winning |
| control | Practice | 24 joint batches, standard search distillation |
| local | Practice | 24 joint batches, add battle-clear feedback |
| full | Practice | 24 joint batches, add battle-clear and resource feedback |

Every sampled draft root gets four streams per legal action. Each sampled combat action gets one. Each batch has 16 paired starts, 48 distillation updates on successful online battles and 96 updates on the same stratified archive, including defeats. Each archive update uses 16 decisions per hero and act group (first or later). The [held-out test](spirejoy/results/graph108-fidelity.json) compares network scores with one common reference search distribution at temperature one and weights openings equally.

The same [combat search](spirejoy/g92_mix.py) is used by the three main arms. A [byte-checked replay](spirejoy/g108_labels.py) recovers encounter outcomes on 1,168 self-play trajectories. During archive updates a linear layer reads the last combat state vector. It predicts the battle result and, in Full, three soft targets drawn from that battle's observed links, flow and reuse. Let $m$ be one for Full and zero for Local. The mean residual over the three resource targets contributes only in Full. The action $a$ comes from our own search rollouts. The student distribution $q$ excludes search.

$$
d=c-\hat c+\frac m3\sum_{t\in\{L,F,E\}}(t-\hat t),\quad
v=\operatorname{clip}(e^{2d},0.25,4),\quad w=v/\operatorname{mean}(v)
$$

$$
L_{\rm replay}=L_{\rm distill}+0.25\left[\operatorname{BCE}(\hat c,c)+\frac m3\sum_t\operatorname{BCE}(\hat t,t)-\mathbb E[w\log q(a\mid s)]\right]
$$

The weights are detached. Only training uses the head. No prediction or outcome goes into the policy input. All decisions from one battle share its target. This limits credit assignment. [Prediction audit](spirejoy/results/graph108-prediction.json) · [Second-act graph interventions](spirejoy/results/graph108-draft.json)

## A10 evaluation

Each row uses the same 1,000 fresh starts per hero without resets. Act columns count clears. The joy-win proxy requires a run victory and mean $J\ge0.70$. A dash indicates an undefined fraction. Caps count as failures. No human joy ratings are estimated. The training simulator uses v0.111.0 and the graph targets v0.115.0. Unmapped relations provide no bonus.

A suffix of `_net` disables tactical search. Off and Boost set Full’s graph coefficient to zero and four respectively. Stock, Extra and Saving change combat temperature and potion cost in search for Control, Local and Full respectively.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 59 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1815 | 0 |
| Ironclad | practice | 137 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2277 | 0 |
| Ironclad | control | 174 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2353 | 0 |
| Ironclad | local | 186 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2366 | 0 |
| Ironclad | full | 174 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2314 | 0 |
| Ironclad | control_net | 19 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1800 | 0 |
| Ironclad | local_net | 15 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1803 | 0 |
| Ironclad | full_net | 25 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1801 | 0 |
| Ironclad | stock | 228 | 11 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2381 | 0 |
| Ironclad | saving | 234 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2396 | 0 |
| Ironclad | extra | 239 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2431 | 0 |
| Ironclad | off | 165 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2278 | 0 |
| Ironclad | boost | 166 | 6 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2301 | 0 |
| Silent | binary | 29 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2089 | 0 |
| Silent | practice | 57 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2681 | 0 |
| Silent | control | 93 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2756 | 0 |
| Silent | local | 91 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2821 | 0 |
| Silent | full | 94 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2762 | 0 |
| Silent | control_net | 5 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2231 | 0 |
| Silent | local_net | 2 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2256 | 0 |
| Silent | full_net | 5 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2248 | 0 |
| Silent | stock | 136 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2826 | 0 |
| Silent | saving | 115 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2808 | 0 |
| Silent | extra | 117 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2873 | 0 |
| Silent | off | 86 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2783 | 0 |
| Silent | boost | 104 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2754 | 0 |

[Training provenance and fork signals](spirejoy/results/graph108-training.json) · [Unseen combat starts](spirejoy/results/graph108-transfer.json) · [Policy checks](spirejoy/results/graph108-audit.json)

## Offer-conditioned pick rates

Each entry gives the percentage and the corresponding pick and offer counts. Skip uses all reward menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) is descriptive only. Survival, progression and the opportunities to see rare cards differ. [Graph context and follow-up](spirejoy/results/graph108-choices.json) · [Observed usage](spirejoy/results/graph108-usage.json)

| Card | Community | binary | practice | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 42.0% (73/174) | 54.0% (108/200) | 52.7% (116/220) | 55.8% (121/217) | 52.4% (119/227) | 28.6% (62/217) | 54.6% (125/229) |
| Juggling | 11.1% | 25.3% (44/174) | 18.0% (39/217) | 17.8% (42/236) | 20.0% (47/235) | 22.5% (53/236) | 18.8% (41/218) | 27.2% (63/232) |
| Stoke | 49.7% | 26.9% (7/26) | 17.1% (6/35) | 17.5% (7/40) | 17.5% (7/40) | 23.8% (10/42) | 23.7% (9/38) | 25.7% (9/35) |
| Thrash | 39.7% | 12.5% (3/24) | 22.2% (8/36) | 21.1% (8/38) | 18.6% (8/43) | 24.2% (8/33) | 27.3% (9/33) | 15.8% (6/38) |
| Ironclad skip | — | 25.0% (1521/6096) | 8.1% (593/7351) | 7.6% (596/7864) | 7.4% (578/7858) | 7.4% (580/7788) | 7.6% (585/7726) | 7.5% (578/7752) |
| Acrobatics | 45.0% | 36.5% (62/170) | 45.5% (76/167) | 48.6% (88/181) | 51.9% (98/189) | 51.7% (92/178) | 40.4% (76/188) | 49.2% (88/179) |
| Adrenaline | 76.0% | 5.6% (1/18) | 55.0% (11/20) | 48.4% (15/31) | 42.3% (11/26) | 35.0% (7/20) | 55.6% (10/18) | 32.0% (8/25) |
| Corrosive Wave | 13.0% | 42.9% (6/14) | 44.4% (8/18) | 50.0% (11/22) | 42.3% (11/26) | 40.0% (8/20) | 45.8% (11/24) | 50.0% (11/22) |
| Envenom | 28.1% | 47.1% (8/17) | 43.8% (7/16) | 60.0% (15/25) | 48.0% (12/25) | 51.7% (15/29) | 41.4% (12/29) | 44.8% (13/29) |
| Grand Finale | 3.7% | 35.3% (6/17) | 17.4% (4/23) | 25.0% (7/28) | 30.0% (9/30) | 29.2% (7/24) | 37.9% (11/29) | 28.0% (7/25) |
| Master Planner | 15.2% | 14.3% (2/14) | 24.0% (6/25) | 32.3% (10/31) | 27.3% (9/33) | 42.9% (15/35) | 24.0% (6/25) | 37.9% (11/29) |
| Prepared | 37.7% | 33.7% (166/492) | 60.7% (321/529) | 59.1% (334/565) | 61.2% (348/569) | 57.7% (318/551) | 47.1% (261/554) | 55.8% (318/570) |
| Silent skip | — | 24.0% (1331/5554) | 6.8% (417/6140) | 4.4% (289/6538) | 4.9% (325/6607) | 6.5% (426/6586) | 7.0% (458/6559) | 6.5% (436/6667) |

## Reproduction

Run these commands from `spirejoy/` in the prepared research workspace. This repository contains code and aggregates. Rerunning training also requires local simulator builds, content tables, self-play archives and self-trained parent checkpoints. The control, frozen archive and room panel require the local Scratch 106 files. Use the same pinned build and offline dependencies as the research workspace. The Apple Silicon research bundle contains exported actors and an offline runner with usage in START.md. No deployed game assistant is changed.

~~~sh
mkdir -p runs/g108
uv run --locked python g108_labels.py train 6
uv run --locked python g108_labels.py valid 6
for arm in local full
do
  uv run --locked --with torch python g108_train.py "$arm" 4
done
uv run --locked python g108_eval.py 4 binary practice control control_net stock
uv run --locked python g108_eval.py 4 local local_net extra full full_net off boost saving
uv run --locked --with torch python g108_proof.py
uv run --locked --with torch python g108_prediction.py
uv run --locked --with torch python g108_draft.py 3
uv run --locked python g108_signal.py
uv run --locked python g108_ceiling.py 3
uv run --locked --with torch python g108_fidelity.py
uv run --locked --with torch python g108_audit.py 2
uv run --locked python g108_transfer.py 2
for arm in control local full
do
  uv run --locked python g108_receipts.py "$arm" 3
done
uv run --locked --with torch python g108_report.py
uv run --locked python g108_repeat.py 4
uv run --locked python g108_checkpoint.py 3
uv run --locked python g108_release.py
~~~
