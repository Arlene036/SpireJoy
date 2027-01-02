# SpireJoy · Scratch 139

**Offline research checkpoint.** The primary policy cleared Act 1 on 236 of 1,000 Ironclad starts and 143 of 1,000 Silent starts. It cleared Act 2 on eight and one, respectively. All nine configurations recorded zero complete wins on these matched A10 starts. The joy-win share among victories is undefined. The in-game assistant is unchanged.

[Full report in Chinese](spirejoy/GRAPH139.md) · [Experiment design](spirejoy/GRAPH139_PLAN.md) · [Results](spirejoy/results/graph139.json) · [Training code](spirejoy/g139_train.py) · [Action audit](spirejoy/results/graph139-audit.json)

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
                  ├─ centered cards → KL to build policy       × .50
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

The [initial target](spirejoy/g134_target.py) limits the full distribution shift to 0.12 in total variation. To correct for changes that would arise even under mismatched outcomes, the [draft trainer](spirejoy/g139_train.py) rotates returns across the offered cards and computes the conditional distribution for each rotation. It subtracts their mean from the observed conditional target and adds this residual to the starting conditional policy. A common scale keeps each result nonnegative and within 0.12 TV of the starting conditional probabilities. The original total take probability and all other targets are preserved. This second bound applies only within cards. The final 192 updates fit fixed targets and retain the initial combat policy when search is removed. The objective contains no reward for following the graph, a named card, skipping, deck size or remaining HP.

$$
\mathcal L=0.50 D_{\rm KL}(T_B\Vert\pi_B)
+0.25 D_{\rm KL}(T_C\Vert\pi_{C+search})
+0.25 D_{\rm KL}(p_0\Vert\pi_C).
$$

## Paired A10 evaluation

The primary configuration uses centered draft targets and [delayed combat pruning](spirejoy/g139_runner.py). For each action in each of three hidden-order worlds, it extends four candidate lines for two turns each before selecting one for two more turns with two trials per turn. The immediate-pruning control selects one after the current turn and runs three trials per turn for four turns. Both have up to 16 turn trials per action per world. Their realized runtimes differ.

- **local** uses the original draft target with immediate pruning. **bridge** changes only search. **context** changes only the draft target. **joint** changes both. The two fits update both towers and yield identical combat parameters.
- **mute** and **louder** scale the learned graph input of joint to zero and four. Both keep the fixed ranking. **guard** is the common self-trained starting point.
- **binary** and **practice** are the win-only and two-stage references. Differences in training exposure, navigation and search prevent a causal comparison of reward schedules.

Each row uses the same 1,000 new starts per hero without retries. Boss columns count arrivals and Act columns count clears. A proxy joy win requires a full victory and $J\geq0.70$. A dash in Joy/win indicates no wins. Human enjoyment and learnability remain unmeasured.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 292 | 60 | 5 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1912 |
| Ironclad | practice | 481 | 177 | 37 | 10 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2365 |
| Ironclad | guard | 591 | 249 | 47 | 10 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2577 |
| Ironclad | local | 587 | 227 | 35 | 11 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2567 |
| Ironclad | bridge | 562 | 224 | 50 | 5 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2517 |
| Ironclad | context | 581 | 224 | 49 | 12 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2569 |
| Ironclad | joint | 569 | 236 | 47 | 8 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2530 |
| Ironclad | mute | 562 | 236 | 43 | 10 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2523 |
| Ironclad | louder | 560 | 227 | 38 | 10 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2504 |
| Silent | binary | 228 | 48 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2160 |
| Silent | practice | 313 | 78 | 12 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2801 |
| Silent | guard | 493 | 149 | 14 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2912 |
| Silent | local | 491 | 148 | 11 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.3001 |
| Silent | bridge | 474 | 134 | 11 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.3010 |
| Silent | context | 498 | 121 | 6 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2985 |
| Silent | joint | 491 | 143 | 23 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.3021 |
| Silent | mute | 497 | 139 | 22 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.3026 |
| Silent | louder | 481 | 142 | 20 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.3009 |

## What depends on the graph?

These interventions hold the state, options and weights fixed at the primary policy's actual draft menus. Flip rates compare each intervention with both paths enabled. Input-TV measures the effect of disabling only the learned path. Signal means some input feature is nonzero.

| Hero | Subset | Menus | Both-off | Input-off | Ranking-off | Input-TV | Skip-change | Absolute-change | Take-skip-flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | all | 8383 | 33.0% (2767/8383) | 1.4% (116/8383) | 31.2% (2616/8383) | 1.161% | -0.073% | 0.217% | 0 |
| Ironclad | signal | 5596 | 49.4% (2767/5596) | 2.1% (116/5596) | 46.7% (2616/5596) | 1.739% | -0.110% | 0.326% | 0 |
| Ironclad | no_signal | 2787 | 0.0% (0/2787) | 0.0% (0/2787) | 0.0% (0/2787) | 0.000% | +0.000% | 0.000% | 0 |
| Ironclad | act1 | 7231 | 30.8% (2224/7231) | 1.2% (84/7231) | 28.9% (2093/7231) | 1.094% | -0.047% | 0.190% | 0 |
| Ironclad | act2 | 1122 | 47.0% (527/1122) | 2.8% (31/1122) | 45.2% (507/1122) | 1.584% | -0.238% | 0.387% | 0 |
| Ironclad | act3 | 30 | 53.3% (16/30) | 3.3% (1/30) | 53.3% (16/30) | 1.452% | -0.271% | 0.336% | 0 |
| Silent | all | 7417 | 30.2% (2243/7417) | 0.8% (60/7417) | 28.3% (2097/7417) | 0.759% | -0.103% | 0.128% | 1 |
| Silent | signal | 4067 | 55.2% (2243/4067) | 1.5% (60/4067) | 51.6% (2097/4067) | 1.385% | -0.188% | 0.235% | 1 |
| Silent | no_signal | 3350 | 0.0% (0/3350) | 0.0% (0/3350) | 0.0% (0/3350) | 0.000% | +0.000% | 0.000% | 0 |
| Silent | act1 | 6801 | 28.4% (1930/6801) | 0.8% (55/6801) | 26.3% (1791/6801) | 0.736% | -0.094% | 0.119% | 1 |
| Silent | act2 | 611 | 50.9% (311/611) | 0.8% (5/611) | 49.8% (304/611) | 1.015% | -0.199% | 0.230% | 0 |
| Silent | act3 | 5 | 40.0% (2/5) | 0.0% (0/5) | 40.0% (2/5) | 1.375% | -0.064% | 0.067% | 0 |

Most top choices that depend on the graph respond to the fixed ranking. On 36 natural Master Planner offers, the mean selection probability was 11.81% with both paths off, 23.93% with fixed ranking alone and 24.65% with both. The policy took it nine times and played it in four runs. No attributable automatic play was recorded in those runs. In one deliberately selected post-activation state, changing the continuation stream produced a trigger in 25 of 32 trials, compared with 26 of 32 for guard. These trials describe one battle.

[Conditional tests](spirejoy/results/graph139-conditional.json) show that the learned input on average shifts probability toward graph-favored cards, conditional on taking a card. Increasing that input fourfold has no clear benefit on held-out continuation returns. Only five of 3,412 training menus yielded any full victories across 66,364 simulated continuations.

In a [post-hoc study](spirejoy/results/graph139-discard.json), 24 discard prompts from that one battle yielded 17 distinct model inputs. Each legal option received 16 paired continuation trials. In one repeated state, both search variants raised the probability of discarding a marked Prepared from 3.53% to over 99.99%. That choice lost all 16 trials despite a higher proxy score. Each alternative won all 16. Search has its own evaluator. This single failure cannot establish a general effect or justify a card preference.

## Reward-card distribution

Taken / offered on the [community sample](spirejoy/V8_FORK_RESULTS.md) and simulated A10 reward screens. Skip uses all reward menus. Encounter mix can differ. The community data is used only for reporting.

| Reward menu | Community | binary | guard | local | context | joint |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 37.1% (78/210) | 43.6% (115/264) | 46.8% (108/231) | 47.2% (116/246) | 43.1% (112/260) |
| Ironclad · Juggling | 11.1% (1571/14151) | 23.1% (39/169) | 14.2% (36/253) | 12.1% (30/248) | 14.5% (37/256) | 16.0% (41/257) |
| Ironclad · Stoke | 49.7% (2782/5602) | 34.8% (8/23) | 16.7% (11/66) | 24.0% (12/50) | 30.2% (16/53) | 22.0% (11/50) |
| Ironclad · Thrash | 39.7% (2213/5572) | 9.1% (2/22) | 28.6% (12/42) | 37.5% (18/48) | 22.6% (12/53) | 23.6% (13/55) |
| Ironclad · Skip | — | 24.1% (1540/6377) | 11.6% (999/8647) | 11.2% (935/8321) | 11.9% (1005/8420) | 10.9% (910/8383) |
| Silent · Acrobatics | 45.0% (4977/11060) | 35.1% (66/188) | 38.9% (88/226) | 41.4% (98/237) | 37.2% (86/231) | 40.2% (92/229) |
| Silent · Adrenaline | 76.0% (3707/4877) | 23.8% (5/21) | 53.6% (15/28) | 78.1% (25/32) | 62.5% (15/24) | 42.9% (15/35) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 44.4% (8/18) | 45.5% (20/44) | 48.6% (18/37) | 51.4% (18/35) | 42.2% (19/45) |
| Silent · Envenom | 28.1% (1372/4886) | 35.5% (11/31) | 28.9% (13/45) | 32.6% (15/46) | 41.4% (12/29) | 38.7% (12/31) |
| Silent · Grand Finale | 3.7% (183/4907) | 8.3% (2/24) | 23.5% (8/34) | 33.3% (12/36) | 25.0% (7/28) | 19.4% (7/36) |
| Silent · Master Planner | 15.2% (736/4847) | 32.0% (8/25) | 23.8% (10/42) | 17.5% (7/40) | 18.9% (7/37) | 25.0% (9/36) |
| Silent · Prepared | 37.7% (12205/32390) | 34.8% (185/531) | 45.4% (279/614) | 50.0% (313/626) | 48.6% (304/625) | 53.5% (348/651) |
| Silent · Skip | — | 24.0% (1416/5904) | 13.1% (972/7426) | 12.6% (936/7423) | 13.2% (964/7291) | 12.9% (959/7417) |

## Reproducibility

[Matched training record](spirejoy/results/graph139-training.json) · [Held-out menus](spirejoy/results/graph139-diagnostics.json) · [Combat evidence](spirejoy/results/graph139-events.json) · [Replay study](spirejoy/results/graph139-resume.json)

The [report](spirejoy/GRAPH139.md) lists commands. Exact reproduction requires local simulator builds, self-play archives and self-trained checkpoints. The repository provides code and aggregate results. The Apple Silicon inference bundle is a separate local artifact.
