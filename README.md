# SpireJoy · Scratch 129

An offline A10 research policy for Ironclad and Silent. A shared Transformer reads game state. Separate blocks specialize in drafting and combat. A directed graph ranks card options and an independent rule model scores events at the end of a run.

**Research only.** All seven policies finished with zero full wins in 14,000 A10 starts. The joint policy reached Act II on 236 Ironclad and 139 Silent starts and cleared Act II on seven and two. Joy per win is undefined. No policy is ready for live use.

Search hid a large shift in the combat policy. On held-out combat menus without search, joint assigned 70.7% and 65.3% mean probability to ending the turn for Ironclad and Silent. An exploratory control constrained the pre-search policy and reduced those rates to 9.7% and 6.4%. Its paired run-score intervals against joint include zero for both heroes. Disabling the graph changed 78 of 275 first choices. Increasing it fourfold changed 16 relative to the default, with no reliable gain.

[Detailed study](spirejoy/GRAPH129.md) · [Training](spirejoy/results/graph129-training.json) · [Outcomes](spirejoy/results/graph129.json) · [Held-out menus](spirejoy/results/graph129-diagnostics.json) · [Combat evidence](spirejoy/results/graph129-events.json) · [Opportunity audit](spirejoy/results/graph129-opportunity.json)

## Policy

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

 TRAINING   [Draft state]                        [Combat state]
           [A] [B+] [C] [Skip]           [Play X] [Play Y] [End] ...
                     │                               │
                     └── Every legal action × 6 ─────┘
                         Matched continuation streams
                         Frozen parent to termination
                                      │
                 Progress + independent battle evidence
                          Split streams 3 + 3
                      ╱                        ╲
       Reweight parent probability       Both halves beat parent?
               target A                   Allocate extra mass D
                      ╲                        ╱
                  Target = (1 − w) A + w D, 0 ≤ w ≤ 0.5
                        ╱                      ╲
        KL(target ‖ build policy)     KL(target ‖ combat policy)
           Train 2B + build head        Train 2C + combat head
                        ╲                      ╱
                          50% build + 50% combat
~~~

## Training

[Random initialization](spirejoy/results/graph103-origin.json) and [checkpoint records](spirejoy/results/graph124-lineage.json) cover the scratch references. No author policy weights or human decisions enter training. Binary uses full wins. Practice uses the independent rule score divided by two for 64 batches, then the average of the score and a win indicator for 64 batches. Optimization and search distillation budgets differ. This comparison cannot isolate the scheduling effect.

The parent is a self-play descendant of the two-stage policy. Three matched updates share the same starts and frozen continuation policy. Each reached menu covers every legal alternative and six paired continuations. The independent scorer uses effective burst, linked effects, additional draws that feed useful plays, and repeated card use. Progress weighs the next battle, a three-battle window and a stage or run completion term at 30%, 40% and 30%. Anchored and joint additionally weight these outcomes by realized battle quality. Survival uses progress alone.

Anchored tilts the parent distribution by the observed returns. Joint and survival can reassign up to half the probability mass to alternatives that beat the parent expectation in both groups of three. Build and combat each minimize KL from their menu target with equal loss weights. Only the task-specific blocks, norms and heads update. No rewards depend directly on named cards, graph agreement, deck size, skipping or remaining HP.

## Fresh A10 starts

Each policy has 1,000 paired starts per hero. A proxy joy win requires a full win and a mean battle score of at least 0.70. A dash marks an undefined ratio. Streak is a separate four-battle diagnostic. Human preference remains unmeasured.

| Hero | Policy | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | J | Streak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 76 | 13 | 2 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.1909 | 0.0762 |
| Ironclad | practice | 144 | 25 | 9 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2279 | 0.1030 |
| Ironclad | parent | 238 | 56 | 10 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2539 | 0.1268 |
| Ironclad | anchored | 265 | 57 | 17 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2590 | 0.1333 |
| Ironclad | survival | 242 | 54 | 11 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2509 | 0.1258 |
| Ironclad | joint | 236 | 48 | 7 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2557 | 0.1269 |
| Silent | binary | 43 | 2 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2151 | 0.0789 |
| Silent | practice | 65 | 5 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2734 | 0.1053 |
| Silent | parent | 148 | 19 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2940 | 0.1271 |
| Silent | anchored | 151 | 17 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2954 | 0.1283 |
| Silent | survival | 148 | 16 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2880 | 0.1262 |
| Silent | joint | 139 | 13 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2923 | 0.1265 |

The [exploratory guard control](spirejoy/results/graph129-guard.json) keeps the joint build policy and adds a pre-search KL penalty of 0.20 for combat. It uses the same held-out starts. The six planned arms appear in the main table.

## Card choices

Picks divided by offers. The [community reference](spirejoy/V8_FORK_RESULTS.md) covers standard solo A10 runs on v0.111.0. Survival affects the menus a policy sees. These figures are evaluation only.

| Reward menu | Community | binary | practice | parent | anchored | survival | joint | guard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 32.9% (70/213) | 59.6% (133/223) | 51.6% (132/256) | 53.1% (139/262) | 47.8% (117/245) | 52.2% (131/251) | 50.4% (132/262) |
| Ironclad · Juggling | 11.1% (1571/14151) | 24.2% (47/194) | 15.9% (35/220) | 17.7% (45/254) | 15.1% (40/265) | 15.4% (42/273) | 17.3% (45/260) | 17.1% (44/258) |
| Ironclad · Stoke | 49.7% (2782/5602) | 37.0% (10/27) | 30.0% (12/40) | 20.0% (12/60) | 17.9% (10/56) | 14.3% (7/49) | 17.0% (8/47) | 21.1% (12/57) |
| Ironclad · Thrash | 39.7% (2213/5572) | 16.0% (4/25) | 20.0% (8/40) | 22.2% (12/54) | 15.4% (10/65) | 19.6% (10/51) | 20.8% (11/53) | 28.8% (15/52) |
| Ironclad · Skip | — | 23.8% (1544/6489) | 8.3% (628/7591) | 7.5% (638/8518) | 8.7% (767/8823) | 9.8% (848/8626) | 11.5% (977/8511) | 11.5% (995/8638) |
| Silent · Acrobatics | 45.0% (4977/11060) | 32.3% (61/189) | 47.6% (91/191) | 42.5% (99/233) | 36.9% (82/222) | 33.6% (75/223) | 35.8% (82/229) | 34.1% (77/226) |
| Silent · Adrenaline | 76.0% (3707/4877) | 18.2% (4/22) | 43.5% (10/23) | 62.5% (20/32) | 62.5% (20/32) | 56.8% (21/37) | 64.7% (22/34) | 71.1% (27/38) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 28.0% (7/25) | 28.0% (7/25) | 51.6% (16/31) | 44.1% (15/34) | 42.4% (14/33) | 40.5% (15/37) | 42.4% (14/33) |
| Silent · Envenom | 28.1% (1372/4886) | 42.9% (6/14) | 40.7% (11/27) | 50.0% (19/38) | 27.0% (10/37) | 50.0% (22/44) | 40.0% (12/30) | 36.7% (11/30) |
| Silent · Grand Finale | 3.7% (183/4907) | 11.8% (2/17) | 13.8% (4/29) | 17.0% (8/47) | 21.7% (10/46) | 15.1% (8/53) | 14.6% (7/48) | 14.3% (6/42) |
| Silent · Master Planner | 15.2% (736/4847) | 0.0% (0/14) | 9.1% (2/22) | 22.6% (7/31) | 38.5% (10/26) | 24.4% (10/41) | 37.5% (15/40) | 24.3% (9/37) |
| Silent · Prepared | 37.7% (12205/32390) | 31.8% (168/529) | 56.2% (334/594) | 54.4% (357/656) | 53.6% (347/647) | 48.3% (331/685) | 50.8% (331/651) | 52.4% (350/668) |
| Silent · Skip | — | 22.9% (1350/5905) | 6.3% (399/6297) | 9.5% (706/7414) | 10.3% (768/7434) | 11.6% (874/7564) | 11.2% (829/7375) | 11.5% (854/7455) |

## Local verification

Run under `spirejoy/` with the local roll122 and roll122salt binaries, self-trained checkpoints, simulator and source records. GitHub contains code and aggregate results. The local Apple Silicon package includes all seven policies and a replay runner. The game advisor remains unchanged.

~~~sh
uv run --locked python g129_bank.py 8 train hold
uv run --locked --with torch python g129_train.py
uv run --locked --with torch python g129_audit.py
uv run --locked --with torch python g129_diagnostics.py
uv run --locked python g129_play.py 6 binary practice parent joint survival anchored
uv run --locked python g129_events.py 2 binary practice parent joint survival anchored report
uv run --locked python g129_scale.py joint parent survival anchored report
uv run --locked python g129_grade.py 5
uv run --locked python g129_startup.py 4
uv run --locked --with torch python g129_guard.py train
uv run --locked python g129_guard.py 4
uv run --locked --with torch python g129_guard_eval.py
uv run --locked --with torch python g129_report.py
uv run --locked --with torch python g129_release.py
~~~
