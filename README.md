# SpireJoy · Scratch 105

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. The policy starts with random weights. It uses the project's simulator, public content features, directed graph and tactical search. No author policy weights, human choices or player ratings are used for training.

**Research checkpoint.** All 15 configurations recorded zero run wins on the paired panel. The joy-win fraction among winners is undefined. With tactical search, Full cleared Act 1 on 154 of 1,000 Ironclad starts and 81 of 1,000 Silent starts. Without search those counts fell to 11 and 7. The corresponding ordinary continuation with search reached 176 and 102. Shifting training toward the last boss concentrated the win signal in a few histories. The graph strongly influenced offered-card rankings at inference. Removing it showed no clear improvement in the underlying network’s agreement with the graph. With the same Full checkpoint, toggling the graph changed at least one sampled card choice in 743 of 1,000 Ironclad runs and 687 of 1,000 Silent runs. Increasing its coefficient from one to four reduced mean J by 0.0052 and 0.0035 respectively.

[Research report in Chinese](spirejoy/GRAPH105.md) · [Protocol](spirejoy/GRAPH105_PLAN.md) · [Evaluation results](spirejoy/results/graph105.json) · [Card offers](spirejoy/results/graph105-choices.json) · [Combat evidence](spirejoy/results/graph105-full-receipts.json)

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
              All continuations update the shared encoder and block 1
              as well as combat block 2C, its final norm and head

 INDEPENDENT  [Battle 1] ... [Battle N] → effective burst, links, flow, reuse
 RULE JOYRM   One score J after the run. No policy weights or graph input.
              Batches 1–64       J / 2
              Batches 65–152    (J + run win) / 2
              Banked only       swap J for accumulated cleared-fight credit at 129
~~~

Each diagram row shows representative tokens in one decision. Every option receives a logit. The two heroes share parameters. Build and combat have different final blocks. A separately fitted map and camp policy stays frozen during the final updates. The graph uses current deck relationships to change the relative probabilities of offered cards. The total chance of taking a card stays fixed when the graph is toggled at a given menu.

## Training

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:152}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g97_joint.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL. [Training code](spirejoy/g105_train.py) · [Training-state sampling](spirejoy/g105_bank.py) · [Initialization check](spirejoy/results/graph103-origin.json)

| Actor | Through batch 128 | Batches 129–152 |
| --- | --- | --- |
| binary | Run win only as terminal reward | — |
| practice | Two stages from the same random initialization | — |
| control | Practice | Ordinary continuation |
| shuffled | Practice | Permuted combat and card positions |
| full | Practice | Late-to-early combat and card positions |
| banked | Practice | Same order as full, with cumulative credit for cleared battles |

Each continuation uses the shared encoder and combat tower for search distillation. The joint optimizer updates both towers. At selected forks each legal action gets a continuation, including skipping when available. Each draft action receives four streams, each combat action one. Full and Shuffled use the same multiset of starting states, policy streams and search modes. Later state visits depend on the learned policy. Each continuation uses 24 batches of 16 paired starting points. The two 128-batch references have a smaller update budget.

The [exploratory arm](spirejoy/GRAPH105_ADDENDUM.md) replaces only the joy term in the last 24 batches with [cumulative credit](spirejoy/joyrm/banked105.py). The original mean can increase after losing a fight. The cumulative version can favor routes with more battles and changes the early reward scale. The divisor 28 is an assumption. Both versions settle the reward once, at the end of the run.

$$
J_{\rm bank}=\min\left(1,\frac{1}{28}\sum_b\mathbf{1}_{\rm cleared,b} j_b\right)
$$

## A10 evaluation

Each row uses the same 1,000 fresh starts per hero, without resets. Act columns count clears. The joy-win proxy requires a run victory and the original mean $J\ge0.70$ for all arms. A dash indicates an undefined fraction. Caps count as failures. No human joy ratings are estimated. The training simulator uses v0.111.0 and the graph targets v0.115.0. Unmapped relations provide no bonus.

A suffix of `_net` disables tactical search. Off and Boost use Full with the graph coefficient set to zero or four. Stock, Saving and Mix_low change both combat temperature and potion cost in search for Control, Full and Shuffled respectively.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 60 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1837 | 0 |
| Ironclad | practice | 128 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2279 | 0 |
| Ironclad | control | 176 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2411 | 0 |
| Ironclad | shuffled | 168 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2368 | 0 |
| Ironclad | full | 154 | 10 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2255 | 0 |
| Ironclad | control_net | 18 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1850 | 0 |
| Ironclad | shuffled_net | 16 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1874 | 0 |
| Ironclad | full_net | 11 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1760 | 0 |
| Ironclad | stock | 221 | 14 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2470 | 0 |
| Ironclad | saving | 185 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2285 | 0 |
| Ironclad | mix_low | 189 | 9 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2435 | 0 |
| Ironclad | off | 152 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2187 | 0 |
| Ironclad | boost | 155 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2203 | 0 |
| Ironclad | banked | 164 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2263 | 0 |
| Ironclad | banked_net | 16 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1836 | 0 |
| Silent | binary | 29 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2086 | 0 |
| Silent | practice | 57 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2717 | 0 |
| Silent | control | 102 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2841 | 0 |
| Silent | shuffled | 83 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2819 | 0 |
| Silent | full | 81 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2751 | 0 |
| Silent | control_net | 6 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2295 | 0 |
| Silent | shuffled_net | 4 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2273 | 0 |
| Silent | full_net | 7 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2324 | 0 |
| Silent | stock | 140 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2912 | 0 |
| Silent | saving | 123 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2849 | 0 |
| Silent | mix_low | 120 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2873 | 0 |
| Silent | off | 77 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2785 | 0 |
| Silent | boost | 83 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2716 | 0 |
| Silent | banked | 96 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2699 | 0 |
| Silent | banked_net | 4 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2235 | 0 |

[Training provenance and fork signals](spirejoy/results/graph105-training.json) · [Unseen combat starts](spirejoy/results/graph105-transfer.json) · [Policy checks](spirejoy/results/graph105-audit.json)

## Offer-conditioned pick rates

Each entry gives the percentage and the corresponding pick and offer counts. Skip uses all reward menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) is descriptive only. Survival, progression and the opportunities to see rare cards differ. [Graph context and follow-up](spirejoy/results/graph105-choices.json) · [Observed usage](spirejoy/results/graph105-usage.json)

| Card | Community | binary | practice | control | shuffled | full | banked | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 36.2% (64/177) | 58.5% (124/212) | 61.7% (142/230) | 62.4% (146/234) | 54.1% (119/220) | 53.6% (111/207) | 35.6% (77/216) | 46.7% (100/214) |
| Juggling | 11.1% | 23.6% (37/157) | 15.3% (31/202) | 13.9% (27/194) | 14.0% (27/193) | 12.6% (24/191) | 19.8% (36/182) | 10.0% (19/190) | 15.8% (30/190) |
| Stoke | 49.7% | 25.0% (4/16) | 23.5% (8/34) | 21.7% (10/46) | 12.8% (5/39) | 8.3% (3/36) | 14.0% (6/43) | 18.9% (7/37) | 6.2% (2/32) |
| Thrash | 39.7% | 12.5% (2/16) | 24.4% (10/41) | 27.8% (10/36) | 21.6% (8/37) | 25.0% (12/48) | 28.9% (11/38) | 22.0% (9/41) | 10.6% (5/47) |
| Ironclad skip | — | 25.3% (1576/6236) | 8.2% (590/7217) | 10.3% (801/7741) | 11.6% (875/7563) | 17.2% (1290/7480) | 10.6% (798/7500) | 17.6% (1285/7321) | 17.3% (1286/7447) |
| Acrobatics | 45.0% | 29.5% (43/146) | 49.1% (84/171) | 47.2% (91/193) | 46.2% (85/184) | 55.6% (105/189) | 47.5% (94/198) | 42.0% (76/181) | 54.1% (99/183) |
| Adrenaline | 76.0% | 38.9% (7/18) | 56.0% (14/25) | 52.9% (18/34) | 54.5% (12/22) | 63.3% (19/30) | 41.2% (14/34) | 73.9% (17/23) | 54.8% (17/31) |
| Corrosive Wave | 13.0% | 30.8% (4/13) | 48.1% (13/27) | 56.7% (17/30) | 73.1% (19/26) | 52.0% (13/25) | 45.8% (11/24) | 11.8% (2/17) | 48.0% (12/25) |
| Envenom | 28.1% | 58.3% (7/12) | 57.1% (12/21) | 34.4% (11/32) | 31.0% (9/29) | 26.3% (5/19) | 52.9% (18/34) | 17.6% (3/17) | 38.1% (8/21) |
| Grand Finale | 3.7% | 14.3% (2/14) | 9.1% (2/22) | 17.9% (5/28) | 21.1% (4/19) | 10.0% (2/20) | 4.8% (1/21) | 18.2% (4/22) | 10.5% (2/19) |
| Master Planner | 15.2% | 52.9% (9/17) | 28.6% (8/28) | 20.0% (6/30) | 18.5% (5/27) | 17.4% (4/23) | 24.0% (6/25) | 21.7% (5/23) | 24.0% (6/25) |
| Prepared | 37.7% | 32.7% (165/504) | 56.1% (307/547) | 60.0% (346/577) | 64.3% (362/563) | 61.7% (345/559) | 51.7% (299/578) | 57.6% (328/569) | 61.7% (341/553) |
| Silent skip | — | 23.8% (1322/5558) | 6.2% (381/6152) | 5.6% (375/6741) | 9.0% (580/6443) | 8.7% (555/6398) | 8.0% (527/6557) | 8.8% (565/6422) | 8.6% (551/6411) |

## Reproduction

Run these commands from `spirejoy/` in the prepared research workspace. This repository contains code and aggregates. Rerunning training also requires local simulator builds, content tables, self-play archives and self-trained parent checkpoints. The Apple Silicon research bundle contains exported actors and an offline runner with usage in START.md. No deployed game assistant is changed.

~~~sh
mkdir -p runs/g105
uv run --locked python g105_bank.py 4
uv run --locked python g105_frontier.py new 4
uv run --locked python g105_frontier.py legacy 4
uv run --locked python g105_pivot.py 4
for arm in shuffled full
do
  uv run --locked --with torch python g105_train.py "$arm" 4
done
uv run --locked --with torch python g105_additional.py 4
uv run --locked python g105_eval.py 4 binary practice control shuffled full control_net shuffled_net full_net off boost stock saving mix_low
uv run --locked python g105_extra_eval.py 4 banked banked_net
uv run --locked --with torch python g105_proof.py
uv run --locked --with torch python g105_audit.py 3
uv run --locked python g105_transfer.py 3
for arm in control shuffled full banked
do
  uv run --locked python g105_receipts.py "$arm" 3
done
uv run --locked --with torch python g105_report.py
uv run --locked python g105_release.py
~~~
