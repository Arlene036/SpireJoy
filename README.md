# SpireJoy · Scratch 136

An offline A10 policy for Ironclad and Silent. Two Transformer towers learn deck building and combat from paired simulated continuations. The independent rule model measures the interactions realized in each fight. A directed graph adjusts the ranking of card offers.

**Research status.** The primary policy cleared Act 2 in 16 of 1,000 Ironclad runs and 1 of 1,000 Silent runs. None of the 13 configurations cleared a full run. The 24,608 training continuations contained zero victories. Removing the explicit victory term produced identical weights across all 47 tensors. No policy has passed the release criteria.

[Matched interventions](spirejoy/results/graph136-boundary.json) found two decisions in one selected diagnostic run where actions with nearly identical immediate outcomes had very different chances of winning the next fight. These conditional replays are excluded from training and headline win rates.

[Detailed evaluation in Chinese](spirejoy/GRAPH136.md) · [Study design](spirejoy/GRAPH136_PLAN.md) · [Paired results](spirejoy/results/graph136.json) · [Trainer](spirejoy/g136_train.py) · [Training record](spirejoy/results/graph136-training.json)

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
                 Boss clear · Boss joy · Next three fights · Victory
                                      │
                          Bounded action targets
                       ╱                        ╲
              Build KL (50%)              Combat KL (25%)
                                          Raw policy retention KL (25%)
~~~

Both heroes use the same parameters. All 47 tensors originate from [random initialization](spirejoy/results/graph103-origin.json). This update trains 14 parameter tensors per tower from a self-trained starting point. It freezes the shared block, navigation and graph. No external policy weights, human decisions or player ratings are used.

The graph scores missing support and available components. It changes only the ranking among cards while preserving the probability of skipping. Combat search adds a logit offset to each action. The search-free controls remove this offset.

## Training objective

The [rule model](spirejoy/joyrm/settled30.py) computes a bounded score for each battle from effective burst, linked resources, productive draws and reuse. The run score is their mean. The two initial stages use joy alone for 64 batches, then joy and victory for 64 batches, including nonzero joy on losses.

$$
J=\mathrm{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),
\qquad R_1=J/2,\quad R_2=(J+W)/2.
$$

The [sampler](spirejoy/g136_bank.py) starts with 8,192 natural runs for training and 2,048 for diagnostics per hero. It branches at boss battles and their preceding reward menus. Every legal action gets four paired continuations under the frozen starting policy. The trainer uses all outcomes, including losses. Each action receives a terminal score

$$
Q=0.35 B_* + 0.20 J_* + 0.20L + 0.25W.
$$

$B_*$ denotes a target boss clear and $J_*$ is that battle’s rule score. Both are zero if the policy fails to reach the battle. $L$ averages the next three clear indicators weighted by $(1+J_i)/2$, counting missing fights as zero on a loss and shortening the window on a win. $W$ denotes full victory.

The [target distribution](spirejoy/g134_target.py) tilts the starting policy toward higher returns and grants additional mass to alternatives that improve in both pairs of streams. Total variation from the starting distribution is bounded by 0.12. These frozen targets train the private towers for 256 Adam steps. The final term preserves the raw combat policy when search is absent.

$$
\mathcal L=0.50 D_{\rm KL}(T_B\Vert\pi_{\rm build})
+0.25 D_{\rm KL}(T_C\Vert\pi_{\rm combat+search})
+0.25 D_{\rm KL}(\pi_{\rm raw,initial}\Vert\pi_{\rm raw}).
$$

## Independent A10 results

Each configuration uses the same 1,000 held-out openings per hero. Joy wins require full victory and a run score of at least 0.70. A dash indicates an undefined rate. These are rule scores. Human enjoyment and transfer to human players remain unmeasured.

* **binary** and **practice** use win-only and two-stage training with different budgets.
* **guard** is the common starting policy. **first** is a reference trained on first-use decisions.
* **reverse** is the primary model. It learns from the last boss back to Act 1. **shuffle** randomly permutes the same batches. **local** removes the explicit victory term. **soft** halves the training search offset.
* The suffixes `_net` and `_half` remove or halve combat search at inference.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 325 | 92 | 7 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.1941 |
| Ironclad | practice | 480 | 183 | 29 | 4 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2331 |
| Ironclad | first | 580 | 243 | 60 | 18 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2565 |
| Ironclad | guard | 583 | 259 | 60 | 9 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2556 |
| Ironclad | shuffle | 582 | 247 | 55 | 11 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2560 |
| Ironclad | reverse | 574 | 248 | 57 | 16 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2568 |
| Ironclad | local | 574 | 248 | 57 | 16 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2568 |
| Ironclad | soft | 591 | 272 | 51 | 13 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2563 |
| Ironclad | guard_net | 311 | 75 | 6 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2118 |
| Ironclad | reverse_net | 291 | 59 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2064 |
| Ironclad | guard_half | 536 | 233 | 54 | 16 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2488 |
| Ironclad | reverse_half | 543 | 248 | 55 | 9 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2493 |
| Ironclad | soft_half | 544 | 232 | 60 | 11 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2492 |
| Silent | binary | 216 | 43 | 7 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2184 |
| Silent | practice | 307 | 90 | 8 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2760 |
| Silent | first | 488 | 133 | 20 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2946 |
| Silent | guard | 479 | 151 | 13 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2925 |
| Silent | shuffle | 483 | 166 | 21 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2897 |
| Silent | reverse | 470 | 150 | 14 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2871 |
| Silent | local | 470 | 150 | 14 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2871 |
| Silent | soft | 470 | 154 | 25 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2847 |
| Silent | guard_net | 223 | 45 | 2 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2541 |
| Silent | reverse_net | 214 | 31 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2477 |
| Silent | guard_half | 471 | 155 | 21 | 5 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2904 |
| Silent | reverse_half | 470 | 147 | 13 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2869 |
| Silent | soft_half | 471 | 147 | 17 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2856 |

## Card offers

Each cell counts picks divided by offers. Skip uses all reward menus. The [community data](spirejoy/V8_FORK_RESULTS.md) cover standard solo A10 games on v0.111.0 and serve only as a descriptive comparison. The policies see different menus as their fights diverge.

| Reward menu | Community | binary | guard | shuffle | reverse | soft |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 41.8% (76/182) | 47.8% (108/226) | 53.3% (120/225) | 55.8% (120/215) | 53.3% (122/229) |
| Ironclad · Juggling | 11.1% (1571/14151) | 24.2% (50/207) | 12.3% (35/284) | 12.1% (32/264) | 15.0% (40/267) | 13.3% (35/263) |
| Ironclad · Stoke | 49.7% (2782/5602) | 25.0% (8/32) | 21.1% (12/57) | 16.7% (9/54) | 28.1% (18/64) | 35.2% (19/54) |
| Ironclad · Thrash | 39.7% (2213/5572) | 25.0% (6/24) | 23.9% (16/67) | 18.6% (13/70) | 25.0% (17/68) | 28.2% (20/71) |
| Ironclad · Skip | — | 24.2% (1612/6663) | 12.4% (1091/8780) | 11.4% (984/8649) | 12.2% (1049/8620) | 12.3% (1075/8752) |
| Silent · Acrobatics | 45.0% (4977/11060) | 35.8% (57/159) | 41.0% (89/217) | 33.9% (77/227) | 33.0% (72/218) | 36.5% (73/200) |
| Silent · Adrenaline | 76.0% (3707/4877) | 35.7% (5/14) | 44.7% (17/38) | 44.2% (19/43) | 54.5% (18/33) | 55.3% (21/38) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 52.2% (12/23) | 44.7% (17/38) | 47.9% (23/48) | 34.3% (12/35) | 44.7% (17/38) |
| Silent · Envenom | 28.1% (1372/4886) | 43.5% (10/23) | 41.9% (18/43) | 35.0% (14/40) | 35.6% (16/45) | 56.5% (26/46) |
| Silent · Grand Finale | 3.7% (183/4907) | 8.0% (2/25) | 15.6% (5/32) | 20.6% (7/34) | 18.8% (6/32) | 27.0% (10/37) |
| Silent · Master Planner | 15.2% (736/4847) | 23.5% (4/17) | 15.8% (6/38) | 11.9% (5/42) | 16.7% (7/42) | 27.3% (9/33) |
| Silent · Prepared | 37.7% (12205/32390) | 36.5% (199/545) | 48.7% (310/636) | 48.4% (311/642) | 48.0% (312/650) | 46.6% (313/672) |
| Silent · Skip | — | 23.9% (1426/5977) | 12.9% (967/7473) | 15.1% (1138/7529) | 14.8% (1089/7364) | 15.0% (1112/7411) |

## Verification

[Held-out actions](spirejoy/results/graph136-diagnostics.json) · [Boss restarts](spirejoy/results/graph136-replay.json) · [Battle evidence](spirejoy/results/graph136-events.json) · [First legal use](spirejoy/results/graph136-startup.json) · [Policy parity](spirejoy/results/graph136-audit.json) · [Tests](spirejoy/test_boss136.py)

Run the commands at the end of the [report](spirejoy/GRAPH136.md) inside the spirejoy directory with the local simulator, self-trained checkpoints and their manifests. Git contains the code and aggregate results. The offline research package runs separately from the live assistant.
