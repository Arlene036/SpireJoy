# SpireJoy · Scratch 138

**Research checkpoint.** The graph changes the first choice on about a third of draft menus. Most of that effect comes from fixed ranking. Turning off the learned input alone changes 2.0% of Ironclad and 1.2% of Silent first choices. Across nine configurations on 1,000 matched A10 starts per hero, none of the 18,000 runs reached full victory. The conditional joy-win rate is undefined. The model remains offline.

[Full report in Chinese](spirejoy/GRAPH138.md) · [Experiment design](spirejoy/GRAPH138_PLAN.md) · [Results](spirejoy/results/graph138.json) · [Training code](spirejoy/g138_train.py) · [Action audit](spirejoy/results/graph138-audit.json)

## What the policy observes

Ironclad and Silent use the same model. The state includes the current hero, floor, act, available resources and legal options. Card tokens include identity, zone, numeric features and available upgrades. A draft option also receives the current number of matching copies divided by five. Combat choice tokens include current card flags. The map and campfire policy is frozen.

~~~text
One bracket = one token. Two snapshots of the same policy.

 BUILD    [Run] [Boss] [Deck pool] [Deck card+] [Deck card ×2] [Relic]
          [Relic pool] [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT   [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
          [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE   [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 Section + entity ID + categorical embeddings + optional pooled IDs
                                  +
 210 numeric fields + 48 static features → symlog → Linear(48) → SiLU → Linear(32)
                                  │
                    [x0] [x1] [x2] ... [xn]
                        Shared block 1 (frozen)
                     ╱                          ╲
      [Take A] [Take B+] [Take C] [Skip]       [Play X] [Play Y] ...
          +        +        +       0                   │
       gA · L   gB · L   gC · L                         │
          │        │        │                           │
       Build Transformer 2B                   Combat Transformer 2C
             RMSNorm                                  RMSNorm
      One score per option                   One score per action
            ╱           ╲                              │
       Take mass       Card scores              Search offsets
       Skip mass       + fixed graph bias       softmax(T=.30)
           │           softmax(T=.35)                  │
           └──────────────────┘                        │
    [P(A)] [P(B+)] [P(C)] [P(Skip)]            [P(X)] [P(Y)] ...

 gA ...   10 directed relation features per candidate, from the current deck
 L        Shared 10 × 32 matrix, initialized to zero, trained on draft outcomes
 Block    U = RMSNorm(X)          Q = UWq     K = UWk     V = UWv
          Y = X + SelfAttention(Q,K,V)       2 heads, 16 channels each
          H = Y + SwiGLU(RMSNorm(Y))         32 → 80 → 32
 Head     wᵀ SiLU(Wo h_option + Ws h_state + Wk e_kind + b) + c
 Map      [Run] [Boss] [Deck ...] [Relics ...] [Route A] [Route B]
 Camp     [Run] [Boss] [Deck ...] [Relics ...] [Rest] [Smith] ...
          Frozen navigation policy with paired search

 Training only
 [Every legal choice] → 4 continuations each → independent rule scorer
                  ├─ draft target   → KL to build policy       × .50
                  └─ combat target  → KL to searched policy    × .25
 [Initial combat distribution]     → KL to raw combat policy  × .25
~~~

A [directed graph](spirejoy/knowledge/README.md) represents possible support between cards. Each offer has ten features covering missing components, the order of earlier acquisitions, available support, duplicates and act. Unknown links contribute zero. The [input layer](spirejoy/g138_model.py) uses one zero-initialized matrix shared by both heroes. The skip token gets no direct offset and can read every offer through attention. The graph targets v0.115.0 and the simulator targets v0.111.0. Unmapped relationships are a limitation.

A second, fixed adjustment adds 1.2 times the gap feature plus 0.8 times the supply feature before ranking cards at temperature 0.35. It preserves the total probability of taking a card. The learned input can change this total. The combat tower combines action scores and search at temperature 0.30.

## Learning signal

The [independent rule model](spirejoy/joyrm/settled30.py) scores effective burst, linked resources, productive draws and productive reuse over a completed trajectory. The policy originates from random initialization. The two-stage reference runs 64 batches with joy alone and 64 with victory plus joy. Neither player actions nor author checkpoints are used.

$$
J=\mathrm{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),
\qquad R_1=J/2,\quad R_2=(J+W)/2.
$$

The initial 64 batches yielded zero full victories. At equal batch count, the win-only reference made 14 main optimizer steps and the two-stage reference made 256 plus additional search training. This comparison cannot isolate the effect of delaying victory rewards.

The current experiment updates the two private towers from a self-trained starting point. It samples every legal action at each selected decision with four matched continuations per action. The training set combines ordinary decisions with boss decisions. The local score for a battle with clear indicator $c$ is $s=0.70c+0.30J_b$. In the primary arm the final boss pair uses the mean of the two local scores. Missing fights contribute zero. The full-run victory indicator $W$ contributes 15% of the return.

$$
Q=0.85s+0.15W
$$

The [target](spirejoy/g134_target.py) limits the change in action distribution to 0.12 in total variation. The final 192 updates fit fixed targets and retain the initial combat policy when search is removed. The objective contains no reward for following the graph, a named card, skipping, deck size or remaining HP.

$$
\mathcal L=0.50 D_{\rm KL}(T_B\Vert\pi_B)
+0.25 D_{\rm KL}(T_C\Vert\pi_{C+search})
+0.25 D_{\rm KL}(p_0\Vert\pi_C).
$$

## Paired A10 evaluation

All policies use the same 1,000 fresh starts per hero without retries. Each row counts runs. A proxy joy win requires a full victory and $J\geq0.70$. A dash means zero wins. Human enjoyment and learnability remain unmeasured.

* **joint** uses graph input and credit across the two final bosses. **bridge** uses paired credit only, **context** uses graph input only and **local** uses neither. All four retain the fixed graph adjustment.
* **mute** and **louder** use joint with the learned input scaled to zero and four, respectively.
* **guard** is the common initial policy. **binary** and **practice** are the win-only and two-stage references. The two references share initial weights and batch counts but differ in effective optimizer updates, search training and navigation.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 301 | 83 | 13 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.1932 |
| Ironclad | practice | 478 | 158 | 31 | 6 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2340 |
| Ironclad | guard | 596 | 263 | 55 | 9 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2535 |
| Ironclad | local | 587 | 254 | 45 | 12 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2554 |
| Ironclad | bridge | 585 | 254 | 46 | 12 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2560 |
| Ironclad | context | 597 | 245 | 43 | 9 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2539 |
| Ironclad | joint | 598 | 252 | 41 | 9 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2540 |
| Ironclad | mute | 596 | 257 | 42 | 11 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2537 |
| Ironclad | louder | 591 | 253 | 42 | 12 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2530 |
| Silent | binary | 240 | 46 | 2 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2151 |
| Silent | practice | 303 | 64 | 6 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2796 |
| Silent | guard | 454 | 136 | 15 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2888 |
| Silent | local | 463 | 135 | 20 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2957 |
| Silent | bridge | 462 | 132 | 17 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2951 |
| Silent | context | 461 | 141 | 18 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2979 |
| Silent | joint | 466 | 139 | 19 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2982 |
| Silent | mute | 462 | 140 | 23 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2983 |
| Silent | louder | 472 | 149 | 20 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2988 |

## Does the graph change decisions?

The [fixed-state audit](spirejoy/results/graph138-natural.json) measures changes in top-ranked action on the same menus. Both-off removes both graph paths. Input-off removes only the learned projection. Ranking-off removes only the fixed adjustment. The skip columns compare full and input-off probabilities among menus with a skip. These effects do not add linearly.

| Hero | Subset | Menus | Both-off | Input-off | Ranking-off | Input-TV | Skip-change | Absolute-change | Take-skip-flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | all | 8498 | 33.0% (2804/8498) | 2.0% (168/8498) | 38.1% (3239/8498) | 1.897% | +0.200% | 0.274% | 0 |
| Ironclad | signal | 5644 | 49.7% (2804/5644) | 3.0% (168/5644) | 57.4% (3239/5644) | 2.857% | +0.302% | 0.413% | 0 |
| Ironclad | no_signal | 2854 | 0.0% (0/2854) | 0.0% (0/2854) | 0.0% (0/2854) | 0.000% | +0.000% | 0.000% | 0 |
| Ironclad | act1 | 7286 | 30.6% (2228/7286) | 1.7% (122/7286) | 35.4% (2578/7286) | 1.735% | +0.190% | 0.243% | 0 |
| Ironclad | act2 | 1181 | 47.3% (559/1181) | 3.9% (46/1181) | 54.6% (645/1181) | 2.892% | +0.255% | 0.460% | 0 |
| Ironclad | act3 | 31 | 54.8% (17/31) | 0.0% (0/31) | 51.6% (16/31) | 2.146% | +0.417% | 0.478% | 0 |
| Silent | all | 7370 | 29.9% (2206/7370) | 1.2% (87/7370) | 34.7% (2556/7370) | 1.544% | +0.217% | 0.232% | 0 |
| Silent | signal | 4077 | 54.1% (2206/4077) | 2.1% (87/4077) | 62.7% (2556/4077) | 2.792% | +0.394% | 0.420% | 0 |
| Silent | no_signal | 3293 | 0.0% (0/3293) | 0.0% (0/3293) | 0.0% (0/3293) | 0.000% | +0.000% | 0.000% | 0 |
| Silent | act1 | 6766 | 28.0% (1894/6766) | 1.2% (78/6766) | 32.4% (2191/6766) | 1.447% | +0.193% | 0.207% | 0 |
| Silent | act2 | 588 | 51.4% (302/588) | 1.5% (9/588) | 60.4% (355/588) | 2.639% | +0.483% | 0.508% | 0 |
| Silent | act3 | 16 | 62.5% (10/16) | 0.0% (0/16) | 62.5% (10/16) | 2.388% | +0.480% | 0.495% | 0 |

On menus where the graph distinguishes cards, the learned input usually reduces the gap made by fixed ranking. It offsets about a tenth of the average gap. A [label rotation check](spirejoy/results/graph138-pressure.json) also showed downward pressure on the fixed coefficient after breaking the match between candidates and outcomes. A [cross-fitted correction](spirejoy/results/graph138-center.json) has inconclusive benefits and is excluded from the deployed research weights.

The Silent selected Master Planner in four natural runs and never played it despite having a legal opportunity in each. In one diagnostic branch, using the card at the first opportunity added 3.5 attributable automatic plays on average. Both alternatives already reached the battle score ceiling and lost. This is a limitation of this proxy in one state.

Across the four training arms, adding the learned input shifted Act 1 clears by −0.55 percentage points for Ironclad and +0.65 for Silent. Both paired 95% bootstrap intervals include zero. Relative to guard, the primary policy improved Silent’s mean rule score by 0.00937. At the eighth shared reward screen, its deck was larger by 0.19 cards on average. None of the observed gains establish human preference.

## Reward-card distribution

Taken / offered on the [community sample](spirejoy/V8_FORK_RESULTS.md) and simulated A10 reward screens. Skip uses all reward menus. Encounter mix can differ. The community data is used only for reporting.

| Reward menu | Community | binary | practice | guard | bridge | joint |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 41.3% (83/201) | 54.9% (129/235) | 53.6% (133/248) | 49.6% (127/256) | 50.2% (129/257) |
| Ironclad · Juggling | 11.1% (1571/14151) | 23.6% (47/199) | 16.5% (36/218) | 16.2% (40/247) | 15.5% (41/265) | 16.0% (41/257) |
| Ironclad · Stoke | 49.7% (2782/5602) | 14.8% (4/27) | 20.5% (9/44) | 25.9% (15/58) | 27.0% (17/63) | 21.9% (14/64) |
| Ironclad · Thrash | 39.7% (2213/5572) | 15.6% (5/32) | 16.7% (7/42) | 21.2% (14/66) | 27.4% (17/62) | 25.4% (16/63) |
| Ironclad · Skip | — | 24.1% (1581/6552) | 7.9% (611/7692) | 12.0% (1032/8587) | 10.7% (915/8543) | 11.0% (934/8498) |
| Silent · Acrobatics | 45.0% (4977/11060) | 31.6% (50/158) | 57.5% (115/200) | 35.8% (77/215) | 36.1% (75/208) | 35.6% (77/216) |
| Silent · Adrenaline | 76.0% (3707/4877) | 15.4% (2/13) | 58.8% (10/17) | 44.0% (11/25) | 36.7% (11/30) | 46.7% (14/30) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 26.1% (6/23) | 57.1% (16/28) | 53.3% (16/30) | 41.7% (15/36) | 35.7% (15/42) |
| Silent · Envenom | 28.1% (1372/4886) | 35.7% (10/28) | 42.9% (12/28) | 39.1% (18/46) | 33.3% (12/36) | 31.6% (12/38) |
| Silent · Grand Finale | 3.7% (183/4907) | 18.5% (5/27) | 20.7% (6/29) | 21.1% (8/38) | 17.9% (7/39) | 16.7% (6/36) |
| Silent · Master Planner | 15.2% (736/4847) | 21.4% (3/14) | 10.0% (2/20) | 23.1% (9/39) | 12.5% (4/32) | 10.8% (4/37) |
| Silent · Prepared | 37.7% (12205/32390) | 38.6% (215/557) | 59.2% (348/588) | 48.5% (313/646) | 48.5% (311/641) | 50.5% (336/665) |
| Silent · Skip | — | 24.2% (1451/6001) | 6.5% (420/6468) | 12.5% (918/7321) | 11.9% (867/7294) | 11.6% (853/7370) |

## Reproducibility

[Matched training record](spirejoy/results/graph138-training.json) · [Held-out menus](spirejoy/results/graph138-diagnostics.json) · [Combat evidence](spirejoy/results/graph138-events.json) · [Replay study](spirejoy/results/graph138-follow.json)

The [report](spirejoy/GRAPH138.md) lists run commands. Exact reproduction requires the local simulator, self-play archives and self-trained checkpoints. The repository contains code and aggregate results. The inference bundle is a local research artifact. The in-game assistant is unchanged.
