# SpireJoy · Scratch 134

Offline research policy for Ironclad and Silent at A10. The primary policy, **chain**, learns how the value of a combat action changes when it also learns the choice that follows it. A directed knowledge graph adjusts draft probabilities. A separate rule-based model scores the combat record when a run ends.

**Research status.** The primary policy cleared Act 1 on 255 of 1,000 Ironclad starts and 148 of 1,000 Silent starts. It cleared Act 2 on 16 and 3 starts. No configuration finished a run. Search-free Act 1 counts were 69 and 28. No policy was deployed.

On 209 held-out plays with a follow-up, backing up the improved second decision changed zero first-choice rankings relative to fitting the decisions separately. The graph changed 33 of 128 Ironclad and 40 of 128 Silent draft recommendations when toggled at inference. The [post-training coverage audit](spirejoy/results/graph134-reach.json) found a later legal action of the same card name on 2,291 of 2,304 simulated take branches. These probes did not update policy weights.

Natural Silent runs played Master Planner in four of 14 runs that acquired it through rewards. None yielded a verified marked auto-play. A higher pick or play rate alone cannot establish a working engine.

[Full evaluation in Chinese](spirejoy/GRAPH134.md) · [Study design](spirejoy/GRAPH134_PLAN.md) · [Paired results](spirejoy/results/graph134.json) · [Trainer](spirejoy/g134_train.py) · [Training record](spirejoy/results/graph134-training.json)

## Policy architecture

~~~text
One bracket = one token. Build and Combat are separate decision snapshots.

 BUILD   [Run] [Boss] [Deck pool] [Relic pool] [Deck card × count] [Relic]
         [Deck card+] [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT  [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
         [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE  [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 A choice token carries its own card state, including the Sly flag.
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
                   Shared Transformer block 1 (frozen)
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
                  Frozen during the current update

 TRAINING     Frozen rollout policy on each legal action
              [Play A]           [Play B]          [Play C] ...
                 │                  │
          [Choice 1] [Choice 2]   No menu
          Q sampled 4 times each   Q sampled 4 times
                 │                  │
          Cross-fitted value    Direct value
                 └──────────────────┘
              Play target, plus separate choice targets
              No future options in the actor input

 LOSS         KL(draft target || build)               × .50
              KL(play and choice targets || combat)   × .25
              KL(frozen raw combat || raw combat)     × .25
~~~

Both heroes use the same parameters. All 47 tensors originate from [random initialization](spirejoy/results/graph103-origin.json). This update trains 14 parameter tensors per tower from a self-trained starting point. It freezes the shared block, navigation and graph. No external policy weights, human decisions or player ratings are used.

The graph scores missing support and available components. It changes only the ranking among cards while preserving the probability of skipping. Combat search adds a logit offset to each action. The search-free controls remove this offset.

## Training objective

The [rule model](spirejoy/joyrm/settled30.py) computes a bounded score for each battle from effective burst, linked resources, productive draws and reuse. The run score is their mean. The two initial stages use joy alone for 64 batches, then joy and victory for 64 batches, including nonzero joy on losses.

$$
J=\mathrm{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),
\qquad R_1=J/2,\quad R_2=(J+W)/2.
$$

The current offline update uses 384 training starts and 128 diagnostic starts per hero. The [sampler](spirejoy/g134_bank.py) tries every legal action at selected drafts and plays, including every immediate multi-option follow-up. Four paired continuation streams follow an excluded replay check. The return combines the next relevant fight, up to three fights and later progress with weights 0.30, 0.40 and 0.30. A cleared battle contributes half credit for survival and half for its rule score. There are no bonuses for graph agreement, named cards, HP, deck size or skipping.

For the primary [target](spirejoy/g134_target.py), two streams select a follow-up distribution and the other two estimate its value. The roles then reverse. The target moves at most 0.12 probability mass in each menu. The actor never receives a future menu as input. The loss combines the build target, combat targets and a reference distribution from the search-free combat network.

$$
L=0.50D_{\rm KL}(T_B\Vert\pi_B)+0.25D_{\rm KL}(T_C\Vert\pi_C)+0.25D_{\rm KL}(r_0\Vert r_\theta).
$$

## Paired evaluation

Each configuration uses the same 1,000 fresh starts per hero. A proxy joy win requires a full win and mean J of at least 0.70. A dash indicates no wins. No human enjoyment rate has been estimated.

* binary and practice are the win-only and two-stage reference recipes. Their training budgets differ.
* guard is the common starting point for four matched updates.
* solo fits the first action. split also trains the follow-up. chain also changes how the first action is valued. pulse mixes in 25% immediate battle quality even on defeat.
* The suffix _net disables combat search.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 311 | 86 | 15 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1922 |
| Ironclad | practice | 472 | 199 | 41 | 14 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2304 |
| Ironclad | guard | 584 | 248 | 45 | 11 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2491 |
| Ironclad | solo | 584 | 262 | 60 | 15 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2542 |
| Ironclad | split | 590 | 259 | 62 | 15 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2561 |
| Ironclad | chain | 590 | 255 | 66 | 16 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2560 |
| Ironclad | pulse | 597 | 253 | 50 | 13 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2565 |
| Ironclad | guard_net | 324 | 79 | 5 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2077 |
| Ironclad | chain_net | 314 | 69 | 4 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2070 |
| Silent | binary | 218 | 45 | 3 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2222 |
| Silent | practice | 297 | 85 | 13 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2838 |
| Silent | guard | 503 | 169 | 17 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.3007 |
| Silent | solo | 475 | 157 | 19 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.3014 |
| Silent | split | 472 | 148 | 21 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.3016 |
| Silent | chain | 474 | 148 | 22 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.3015 |
| Silent | pulse | 476 | 148 | 20 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2997 |
| Silent | guard_net | 223 | 31 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2598 |
| Silent | chain_net | 221 | 28 | 2 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2555 |

## Draft behavior

Each cell reports picks per offer. The [community sample](spirejoy/V8_FORK_RESULTS.md) uses solo A10 runs in v0.111.0. The simulation and the graph use v0.111.0 and v0.115.0 respectively. Different trajectories reach different offers.

| Reward menu | Community | binary | practice | guard | chain | pulse |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 36.9% (79/214) | 54.9% (134/244) | 38.7% (105/271) | 45.4% (122/269) | 45.6% (120/263) |
| Ironclad · Juggling | 11.1% (1571/14151) | 24.6% (45/183) | 17.5% (40/228) | 21.1% (50/237) | 14.4% (35/243) | 14.5% (35/241) |
| Ironclad · Stoke | 49.7% (2782/5602) | 3.7% (1/27) | 29.5% (13/44) | 18.6% (11/59) | 21.8% (12/55) | 18.2% (10/55) |
| Ironclad · Thrash | 39.7% (2213/5572) | 10.7% (3/28) | 18.2% (8/44) | 24.1% (14/58) | 19.3% (11/57) | 20.4% (11/54) |
| Ironclad · Skip | — | 22.9% (1499/6534) | 8.4% (680/8088) | 11.9% (1026/8649) | 10.7% (935/8773) | 10.6% (922/8719) |
| Silent · Acrobatics | 45.0% (4977/11060) | 40.8% (71/174) | 49.5% (98/198) | 39.8% (92/231) | 45.9% (100/218) | 45.8% (99/216) |
| Silent · Adrenaline | 76.0% (3707/4877) | 19.2% (5/26) | 65.2% (15/23) | 56.8% (25/44) | 61.0% (25/41) | 64.9% (24/37) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 27.3% (6/22) | 65.0% (13/20) | 43.2% (19/44) | 51.6% (16/31) | 51.4% (18/35) |
| Silent · Envenom | 28.1% (1372/4886) | 44.4% (12/27) | 39.4% (13/33) | 47.6% (20/42) | 31.6% (12/38) | 50.0% (19/38) |
| Silent · Grand Finale | 3.7% (183/4907) | 18.8% (3/16) | 10.0% (2/20) | 15.4% (6/39) | 18.8% (6/32) | 17.1% (6/35) |
| Silent · Master Planner | 15.2% (736/4847) | 35.0% (7/20) | 32.4% (11/34) | 31.6% (12/38) | 33.3% (14/42) | 28.9% (11/38) |
| Silent · Prepared | 37.7% (12205/32390) | 36.5% (201/551) | 60.6% (361/596) | 48.5% (322/664) | 48.1% (314/653) | 47.9% (307/641) |
| Silent · Skip | — | 24.0% (1423/5924) | 6.4% (421/6575) | 12.9% (968/7493) | 11.2% (832/7415) | 11.5% (853/7412) |

## Verification

[Held-out action diagnostics](spirejoy/results/graph134-diagnostics.json) · [Battle evidence](spirejoy/results/graph134-events.json) · [First legal use](spirejoy/results/graph134-startup.json) · [Policy parity](spirejoy/results/graph134-audit.json) · [Tests](spirejoy/test_chain134.py)

Run the commands at the end of the [report](spirejoy/GRAPH134.md) inside the spirejoy directory with local simulator binaries and prior self-trained checkpoints. Git contains code and aggregate results. The research package is separate from the live assistant.
