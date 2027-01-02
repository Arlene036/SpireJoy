# SpireJoy · Scratch 135

An offline A10 policy for Ironclad and Silent. The primary policy, **first**, learns from every legal reward action and from the first combat decision at which the acquired card can be played. It can play a different card, end the turn or choose any other legal action. The rule model scores what the policy accomplishes in battle. The graph can influence which card the policy picks.

**Research status.** All 11 configurations recorded zero full wins across 22,000 runs on 2,000 paired hero and opening combinations. The primary policy cleared Act 1 in 264 of 1,000 Ironclad starts and 156 of 1,000 Silent starts. It cleared Act 2 in 14 and one. No configuration was deployed.

Sampling the first legal play covered 2,291 eligible training branches, up from 435 with random decisions. The matched update changed the top play on only 1.06% of Ironclad and 0.78% of Silent held-out opportunities, weighted by opening. In six natural runs with Master Planner, the primary policy played it once and had no verified marked auto-play.

Removing the knowledge graph at inference changed the top recommendation on 36 of 128 Ironclad menus and 43 of 128 Silent menus. Neither the default graph nor a fourfold offset showed a reliable local return advantage in these probes.

[Evaluation in Chinese](spirejoy/GRAPH135.md) · [Study design](spirejoy/GRAPH135_PLAN.md) · [Paired results](spirejoy/results/graph135.json) · [Trainer](spirejoy/g135_train.py) · [Training record](spirejoy/results/graph135-training.json)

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

 TRAINING    Same draft and legal alternatives for every arm
             [Take A] [Take B] [Take C] [Skip]
                │        │        │       │
             Paired combat states after each draft action
             [Uniform menu] or [First legal use, same fight]
             [Option 1] [Option 2] ... [End turn]
                      Score all legal actions
                      Four paired returns per action

 LOSS        KL(draft target || build)              × .50
             KL(play target || searched combat)     × .25
             KL(frozen raw combat || raw combat)    × .25
~~~

Both heroes use the same parameters. All 47 tensors originate from [random initialization](spirejoy/results/graph103-origin.json). This update trains 14 parameter tensors per tower from a self-trained starting point. It freezes the shared block, navigation and graph. No external policy weights, human decisions or player ratings are used.

The graph scores missing support and available components. It changes only the ranking among cards while preserving the probability of skipping. Combat search adds a logit offset to each action. The search-free controls remove this offset.

## Training objective

The [rule model](spirejoy/joyrm/settled30.py) computes a bounded score for each battle from effective burst, linked resources, productive draws and reuse. The run score is their mean. The two initial stages use joy alone for 64 batches, then joy and victory for 64 batches, including nonzero joy on losses.

$$
J=\mathrm{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),
\qquad R_1=J/2,\quad R_2=(J+W)/2.
$$

The [sampler](spirejoy/g135_bank.py) uses 384 training starts and 128 diagnostic starts per hero. It tries every legal action at one reward menu per start. Each branch supplies a pair of combat decisions. One is the first legal use of a card with the chosen name, including any other copy. The other is sampled uniformly within that fight. If the card cannot be played or the policy skips, both groups share a random subsequent decision. A branch with no combat menu still contributes to draft training.

The simulator checks the original trajectory, then runs four paired continuations for every legal action at each selected decision. The [return](spirejoy/joyrm/post127.py) combines performance in the first fight, up to three fights and later progress with weights 0.30, 0.40 and 0.30. Each fight won contributes half credit for victory and half for its rule score in the first two terms. No bonus depends on card names, deck size, HP, skipping, playing a newly acquired card or agreeing with the graph.

The [target](spirejoy/g129_objective.py) reweights the frozen distribution using estimated returns. Extra exploratory mass requires support from both pairs of continuation streams. The primary update moves at most 0.12 total probability mass per menu in the target. Each opening has equal weight. The update fits both private towers for six epochs, 288 optimizer steps in all. The last term anchors the search-free combat distribution to the starting network.

$$
L=0.50D_{\rm KL}(T_B\Vert\pi_B)+0.25D_{\rm KL}(T_C\Vert\pi_C)+0.25D_{\rm KL}(r_0\Vert r_\theta).
$$

## Learning signal

Across 12,276 draft continuations and 120,744 combat continuations, the training bank contained zero full victories. These continuations share openings. A terminal victory bonus alone cannot separate any pair of actions in this sample. The local progress and battle terms still vary. Only 18 primary training branches reached a selected Act 3 combat decision. The [late restart probe](spirejoy/results/graph135-late.json) reuses six training openings and is excluded from all test rates.

In a [post-hoc audit](spirejoy/results/graph135-confirm.json), 29 continuations reached the second Act 3 boss. Only one of those histories produced any wins after testing every legal action at each turn’s first multi-action play. In a fresh set of 32 streams at one turn, fixing the opening play to Burning Pact produced eight wins. The starting actor assigned that move 1.61% probability before combat search and 0.009% afterward. Its preferred action, Colossus, produced zero in those 32 streams. All eight scores fell below 0.70. These conditional results are excluded from the test set and the training targets.

## Paired evaluation

Each policy uses the same 1,000 fresh starts per hero. A proxy joy win requires a full win and mean J of at least 0.70. A dash in the joy per win column means the policy had no wins. This experiment did not measure human enjoyment.

* **binary** and **practice** are win-only and two-stage reference recipes. Their training budgets differ.
* **guard** is the common starting policy. **chain** is a reference trained with follow-up choices.
* **first** and **random** compare first legal use with a random decision in the same battle. **focus** and **wide** repeat this comparison without the final combat target movement limit. All four have identical build parameters.
* The suffix `_net` removes combat search while keeping navigation and the knowledge graph.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 328 | 104 | 12 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.1935 |
| Ironclad | practice | 445 | 168 | 30 | 7 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2325 |
| Ironclad | chain | 586 | 252 | 57 | 9 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2555 |
| Ironclad | guard | 591 | 256 | 60 | 16 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2548 |
| Ironclad | random | 587 | 252 | 59 | 10 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2556 |
| Ironclad | first | 585 | 264 | 63 | 14 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2556 |
| Ironclad | wide | 585 | 268 | 72 | 18 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2581 |
| Ironclad | focus | 563 | 256 | 63 | 12 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2548 |
| Ironclad | guard_net | 317 | 81 | 2 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2092 |
| Ironclad | first_net | 295 | 66 | 4 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2084 |
| Ironclad | focus_net | 251 | 45 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2023 |
| Silent | binary | 230 | 49 | 3 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2138 |
| Silent | practice | 305 | 66 | 10 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2760 |
| Silent | chain | 472 | 149 | 19 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2945 |
| Silent | guard | 471 | 144 | 23 | 4 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2903 |
| Silent | random | 471 | 158 | 19 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2952 |
| Silent | first | 475 | 156 | 19 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2926 |
| Silent | wide | 467 | 149 | 11 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2924 |
| Silent | focus | 482 | 156 | 17 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2947 |
| Silent | guard_net | 225 | 37 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2535 |
| Silent | first_net | 225 | 27 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2524 |
| Silent | focus_net | 178 | 24 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2449 |

## Reward offers

Each cell counts picks divided by offers. Skip uses all reward menus. The [community figures](spirejoy/V8_FORK_RESULTS.md) cover standard solo A10 games on v0.111.0 and serve only as a descriptive comparison. The policies see different menus as their fights diverge.

| Reward menu | Community | binary | guard | random | first | focus |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 39.6% (82/207) | 48.3% (129/267) | 48.3% (131/271) | 47.3% (123/260) | 46.9% (121/258) |
| Ironclad · Juggling | 11.1% (1571/14151) | 19.8% (41/207) | 15.6% (46/295) | 16.5% (45/273) | 15.0% (40/266) | 17.5% (47/268) |
| Ironclad · Stoke | 49.7% (2782/5602) | 16.1% (5/31) | 22.9% (11/48) | 26.5% (13/49) | 25.4% (16/63) | 16.4% (9/55) |
| Ironclad · Thrash | 39.7% (2213/5572) | 6.1% (2/33) | 26.8% (15/56) | 31.8% (21/66) | 32.8% (20/61) | 31.5% (17/54) |
| Ironclad · Skip | — | 23.8% (1611/6766) | 12.2% (1062/8716) | 11.7% (1020/8708) | 11.9% (1042/8760) | 11.7% (1009/8631) |
| Silent · Acrobatics | 45.0% (4977/11060) | 35.3% (65/184) | 37.7% (86/228) | 38.9% (89/229) | 42.4% (97/229) | 39.8% (88/221) |
| Silent · Adrenaline | 76.0% (3707/4877) | 13.6% (3/22) | 50.0% (18/36) | 47.8% (22/46) | 47.5% (19/40) | 47.2% (17/36) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 18.2% (4/22) | 39.6% (19/48) | 39.0% (16/41) | 38.9% (14/36) | 35.9% (14/39) |
| Silent · Envenom | 28.1% (1372/4886) | 45.0% (9/20) | 34.5% (10/29) | 50.0% (19/38) | 46.7% (14/30) | 42.9% (15/35) |
| Silent · Grand Finale | 3.7% (183/4907) | 23.8% (5/21) | 27.5% (11/40) | 15.6% (5/32) | 16.2% (6/37) | 25.6% (10/39) |
| Silent · Master Planner | 15.2% (736/4847) | 12.5% (3/24) | 17.8% (8/45) | 13.6% (6/44) | 15.0% (6/40) | 18.8% (9/48) |
| Silent · Prepared | 37.7% (12205/32390) | 30.7% (152/495) | 48.1% (308/640) | 48.9% (317/648) | 47.5% (302/636) | 47.1% (304/646) |
| Silent · Skip | — | 23.1% (1369/5929) | 12.0% (888/7374) | 11.3% (848/7476) | 11.2% (833/7438) | 11.7% (876/7477) |

## Verification

[Held-out actions](spirejoy/results/graph135-diagnostics.json) · [Split-sample test](spirejoy/results/graph135-transfer.json) · [Battle evidence](spirejoy/results/graph135-events.json) · [First legal use](spirejoy/results/graph135-startup.json) · [Policy parity](spirejoy/results/graph135-audit.json) · [Tests](spirejoy/test_follow135.py)

Run the commands at the end of the [report](spirejoy/GRAPH135.md) inside the spirejoy directory with the local simulator, the self-trained checkpoints and the draft bank. Git contains the code and aggregate results. The offline research package runs separately from the live assistant.
