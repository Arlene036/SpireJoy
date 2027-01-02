# SpireJoy · Scratch 137

An offline A10 policy for Ironclad and Silent. Two Transformer towers learn deck building and combat from paired simulated continuations. An independent rule model measures interactions realized in combat. A directed graph adjusts the ranking of card offers.

**Research status.** The main policy won zero of 1,000 full runs for each hero. Across the matched four-policy comparison, adding the second encounter reduced Act 1 clearance by 2.30 percentage points for Ironclad and 1.55 for Silent. No policy was installed in the live assistant.

**Interpreting the results.** Turning off the graph changed the top choice in 3,017 of 8,659 Ironclad and 2,270 of 7,180 Silent menus. The graph can alter the ranking among cards while leaving the probability of skipping unchanged. In a [post hoc check](spirejoy/results/graph137-follow.json) of one training opening, the highest-ranked pick led to six wins in 64 fresh continuations. Skipping led to 18. These conditional wins are excluded from full-run results.

[Detailed evaluation in Chinese](spirejoy/GRAPH137.md) · [Study design](spirejoy/GRAPH137_PLAN.md) · [Paired results](spirejoy/results/graph137.json) · [Trainer](spirejoy/g137_train.py) · [Training record](spirejoy/results/graph137-training.json)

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

 TRAINING    One snapshot per selected boss turn or preceding reward
             [Option A] [Option B] ... [Every other legal action]
                 │          │                     │
             Four matched continuations per action under frozen guard
                 └──── Terminal record → Independent rule model ────┘
                 Score(boss)           Score(next encounter)
                           ╲         50/50        ╱
                                      │
                          Action distributions
                       ╱                        ╲
              Build KL (50%)              Combat KL (25%)
                                          Raw retention KL (12.5%)
                                          Raw action target KL (12.5%)
~~~

Both heroes use the same parameters. All 47 tensors originate from [random initialization](spirejoy/results/graph103-origin.json). This update trains 14 parameter tensors per tower from a self-trained starting point. It freezes the shared block, navigation and graph. No external policy weights, human decisions or player ratings are used.

The graph scores missing support and available components. It changes only the ranking among cards while preserving the probability of skipping. Combat search adds a logit offset to each action. The search-free controls remove this offset.

## Training objective

The [rule model](spirejoy/joyrm/settled30.py) computes a bounded score for each battle from effective burst, linked resources, productive draws and reuse. The run score is their mean. The two initial stages use joy alone for 64 batches, then joy and victory for 64 batches, including nonzero joy on losses.

$$
J=\mathrm{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),
\qquad R_1=J/2,\quad R_2=(J+W)/2.
$$

The [sampler](spirejoy/g137_bank.py) collects 8,192 training and 2,048 diagnostic openings per hero. Additional attempts at failed encounters are allowed only during training and diagnostic collection. Each selected decision includes every legal action, with four matched continuations per action under the starting policy.

The final update uses two consecutive fights. The first is the target boss and the second is the next encounter. In Act 3 the second encounter is the final boss. A missing encounter scores zero. The clear indicator $c_i$ and battle score $J_i$ give the local return

$$
s_i=0.70c_i+0.30J_i,\qquad Q=(s_1+s_2)/2.
$$

The [distribution target](spirejoy/g129_objective.py) shifts probability toward higher returns. Alternatives get extra mass if they outperform the original distribution in both disjoint pairs of continuations. Build and searched combat targets limit total variation from the starting distribution to 0.12. The raw target uses the starting combat network without the search offset or the final cap. The two towers share a schedule of 192 Adam updates, including 64 per act. The main model fits the fixed targets with

$$
\begin{aligned}
\mathcal L={}&0.50 D_{\rm KL}(T_B\Vert\pi_{\rm build})
+0.25 D_{\rm KL}(T_C\Vert\pi_{\rm combat+search})\\
&+0.125 D_{\rm KL}(\pi_{\rm raw,initial}\Vert\pi_{\rm raw})
+0.125 D_{\rm KL}(T_R\Vert\pi_{\rm raw}).
\end{aligned}
$$

## Independent A10 results

Each policy plays the same 1,000 fresh openings per hero with no restarts. A joy win requires full victory and a run score of at least 0.70. A dash marks an undefined rate. These are rule scores. Human enjoyment and transfer to human players remain unmeasured.

* **tandem** uses both encounters and the new raw combat target. **span** uses both encounters with raw retention alone. **immediate** and **rawone** are their respective single-encounter controls for span and tandem.
* **guard** is the shared starting point. **reverse** is a comparison policy trained in reverse stage order.
* **binary** and **practice** are win-only and two-stage references with different budgets.
* The suffixes `_net` and `_half` remove or halve combat search at inference.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 320 | 77 | 12 | 3 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.1988 |
| Ironclad | practice | 477 | 192 | 29 | 9 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2361 |
| Ironclad | reverse | 578 | 251 | 47 | 7 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2558 |
| Ironclad | guard | 607 | 282 | 67 | 10 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2605 |
| Ironclad | immediate | 586 | 273 | 54 | 13 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2603 |
| Ironclad | span | 582 | 240 | 53 | 13 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2588 |
| Ironclad | rawone | 585 | 266 | 49 | 13 | 7 | 0/1,000 | 0.0% | — | 0.0% | 0.2611 |
| Ironclad | tandem | 583 | 253 | 59 | 8 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2579 |
| Ironclad | guard_net | 318 | 93 | 7 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2134 |
| Ironclad | tandem_net | 314 | 65 | 7 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2142 |
| Ironclad | guard_half | 605 | 258 | 62 | 18 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2609 |
| Ironclad | tandem_half | 585 | 260 | 64 | 16 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2563 |
| Silent | binary | 213 | 40 | 6 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2163 |
| Silent | practice | 297 | 78 | 3 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2749 |
| Silent | reverse | 444 | 144 | 14 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2812 |
| Silent | guard | 462 | 154 | 16 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2931 |
| Silent | immediate | 447 | 150 | 9 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2917 |
| Silent | span | 453 | 141 | 12 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2895 |
| Silent | rawone | 442 | 149 | 11 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2893 |
| Silent | tandem | 444 | 127 | 12 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2880 |
| Silent | guard_net | 203 | 30 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2504 |
| Silent | tandem_net | 206 | 34 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2495 |
| Silent | guard_half | 455 | 134 | 11 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2933 |
| Silent | tandem_half | 449 | 132 | 13 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2897 |

## Card offers

Each cell counts picks divided by offers. Skip uses all reward menus. The [community data](spirejoy/V8_FORK_RESULTS.md) cover standard solo A10 games on v0.111.0 and serve only as a descriptive comparison. The policies see different menus as their fights diverge.

| Reward menu | Community | binary | practice | guard | reverse | tandem |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 40.2% (96/239) | 53.3% (128/240) | 49.0% (149/304) | 53.5% (146/273) | 51.0% (151/296) |
| Ironclad · Juggling | 11.1% (1571/14151) | 19.9% (42/211) | 18.6% (44/237) | 15.9% (44/276) | 13.3% (36/270) | 15.9% (44/276) |
| Ironclad · Stoke | 49.7% (2782/5602) | 28.6% (8/28) | 19.5% (8/41) | 23.7% (14/59) | 23.7% (14/59) | 23.3% (14/60) |
| Ironclad · Thrash | 39.7% (2213/5572) | 0.0% (0/26) | 27.3% (12/44) | 28.6% (16/56) | 24.4% (11/45) | 25.0% (14/56) |
| Ironclad · Skip | — | 23.2% (1546/6663) | 8.1% (646/7971) | 11.5% (1015/8850) | 11.9% (1023/8576) | 12.5% (1085/8659) |
| Silent · Acrobatics | 45.0% (4977/11060) | 35.0% (69/197) | 51.9% (108/208) | 35.6% (94/264) | 35.4% (92/260) | 37.6% (97/258) |
| Silent · Adrenaline | 76.0% (3707/4877) | 15.0% (3/20) | 54.2% (13/24) | 48.6% (17/35) | 50.0% (15/30) | 34.5% (10/29) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 10.0% (2/20) | 53.8% (14/26) | 43.8% (21/48) | 46.9% (23/49) | 35.0% (14/40) |
| Silent · Envenom | 28.1% (1372/4886) | 42.9% (9/21) | 45.2% (14/31) | 41.2% (14/34) | 46.8% (22/47) | 38.9% (14/36) |
| Silent · Grand Finale | 3.7% (183/4907) | 26.7% (4/15) | 34.4% (11/32) | 19.5% (8/41) | 33.3% (13/39) | 19.4% (6/31) |
| Silent · Master Planner | 15.2% (736/4847) | 13.6% (3/22) | 10.7% (3/28) | 28.9% (11/38) | 27.0% (10/37) | 14.3% (6/42) |
| Silent · Prepared | 37.7% (12205/32390) | 34.8% (183/526) | 55.7% (307/551) | 46.9% (300/640) | 46.5% (283/608) | 42.6% (260/611) |
| Silent · Skip | — | 23.2% (1381/5956) | 6.7% (431/6401) | 13.2% (968/7356) | 13.9% (1010/7271) | 14.0% (1006/7180) |

## Verification

[Held-out actions](spirejoy/results/graph137-diagnostics.json) · [Boss restarts](spirejoy/results/graph137-replay.json) · [Action replication](spirejoy/results/graph137-confirm.json) · [Battle evidence](spirejoy/results/graph137-events.json) · [First legal use](spirejoy/results/graph137-startup.json) · [Policy parity](spirejoy/results/graph137-audit.json) · [Tests](spirejoy/test_pair137.py)

Run the commands at the end of the [report](spirejoy/GRAPH137.md) inside the spirejoy directory with the local simulator, self-trained checkpoints and their manifests. Git contains the code and aggregate results. The offline research package runs separately from the live assistant.
