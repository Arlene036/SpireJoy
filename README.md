# SpireJoy · Scratch 128

An offline A10 research policy for Ironclad and Silent. The two heroes share one Transformer with specialized build and combat blocks. A directed graph reweights candidate cards. A separate rule model scores observed outcomes after play.

**Research checkpoint only.** The joint policy cleared Act I on 274 of 1,000 Ironclad starts and 136 of 1,000 Silent starts. It cleared Act II on 14 and 3. None of the seven policies won a full run. Joy per win is undefined. Of 2,000 joint runs, 470 included a battle scoring at least 0.70. None averaged 0.70 across all battles.

Against the matched progress-only update, joint gained 0.00368 and 0.01089 in mean rule score for Ironclad and Silent. Both differences against the parent include zero in their 95% paired intervals. On 217 held-out offers, disabling the graph changed 58 first choices. Training alone changed eight. The crossed evaluation found no clear interaction between the two updated towers.

[Study and limitations](spirejoy/GRAPH128.md) · [Training](spirejoy/results/graph128-training.json) · [Terminal scoring](spirejoy/joyrm/post127.py) · [Paired runs](spirejoy/results/graph128.json) · [Crossed evaluation](spirejoy/results/graph128-cross.json) · [Repeatability](spirejoy/results/graph128-signal.json)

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

 TRAINING        One first-act reward menu per reached opening
                [A]          [B+]          [C]         [Skip]
                  Three paired continuations per legal option
                                    │
                 Independent terminal rule model + outcomes
                       ╱                          ╲
           Compare different picks         Compare the same pick
           across matched streams          across three streams
                      │                             │
           Soft draft target                 Combat advantage
           over all options                 from next battle
                      │                             │
             KL(target ‖ policy)          Clipped PPO + 0.05 KL
                      │                             │
             Train 2B + build head         Train 2C + combat head
                       ╲                           ╱
                         50% draft + 50% combat
~~~

Each candidate is an action token. The model predicts the total probability of taking a card. Within that mass it ranks the cards using logits plus 1.2 times gap and 0.8 times supply from the graph, at temperature 0.35. Turning off these terms leaves skip probability intact at that decision. The graph targets v0.115.0, the simulator v0.111.0. Unmapped links contribute no bonus. Combat inference uses sampled search and temperature 0.30. Route and camp decisions use a frozen self-trained policy.

## Training

Initialization uses the project's [random seed audit](spirejoy/results/graph103-origin.json) and [two-stage checkpoints](spirejoy/results/graph124-lineage.json). There are no externally trained policy weights or human action labels. The binary control uses 128 batches of win-only reward. Practice uses 64 batches with $J/2$ followed by 64 batches with $(J+W)/2$. A win sets $W=1$. The full-run score $J$ averages normalized burst (35%), linked outcomes (30%), effective draw (20%) and instance reuse (15%) across battles. None of the initial 64 batches contained a win. The binary control received fewer optimizer updates. The difference between these recipes cannot isolate the effect of delaying the win reward.

The update uses 873 reached first-act menus from 1,024 assigned openings. The parent policy continues self-play after the two-stage schedule. Each of 3,483 options has three matched continuations. Survival combines the next clear, the mean of the next three clears and a stage/full victory term with weights of 30%, 40% and 30%. Joint additionally weights realized outcomes with the independent battle score. The draft target reweights the parent distribution using two streams at a time. Combat uses clipped PPO with the other two outcomes for the same pick as a baseline. Both losses get equal weight. Only private blocks, final normalization and heads receive gradients. Build-only and combat-only exports each replace one parent tower with its joint counterpart. There are no bonuses for card identity, graph agreement, skipping, deck size or remaining HP.

The [independent menu test](spirejoy/results/graph128-alignment.json) checks recommendation changes with and without the graph. The [score audit](spirejoy/results/graph128-scale.json) distinguishes individual highlights from a high whole-run average. The [Chinese report](spirejoy/GRAPH128.md) gives the losses, the crossed interventions and their limitations.

## Fresh A10 starts

Seven actors share the same 1,000 openings per hero. A proxy joy win requires a full win and $J \ge 0.70$. A dash indicates an undefined ratio. Streak is a separate four-battle diagnostic. Human preference remains unmeasured. The [first legal play audit](spirejoy/results/graph128-startup.json) covers seven states and 306 evaluation-only continuations. The case study does not supply training labels.

| Hero | Policy | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | J | Streak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 80 | 10 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1899 | 0.0757 |
| Ironclad | practice | 167 | 41 | 8 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2321 | 0.1072 |
| Ironclad | parent | 284 | 64 | 14 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2540 | 0.1323 |
| Ironclad | build_only | 276 | 65 | 21 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2594 | 0.1360 |
| Ironclad | combat_only | 271 | 49 | 12 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2517 | 0.1301 |
| Ironclad | survival | 267 | 62 | 16 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2538 | 0.1298 |
| Ironclad | joint | 274 | 61 | 14 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2574 | 0.1341 |
| Silent | binary | 38 | 1 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2187 | 0.0798 |
| Silent | practice | 72 | 5 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2783 | 0.1072 |
| Silent | parent | 143 | 21 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2884 | 0.1245 |
| Silent | build_only | 143 | 25 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2937 | 0.1257 |
| Silent | combat_only | 138 | 20 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2856 | 0.1213 |
| Silent | survival | 124 | 10 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2805 | 0.1189 |
| Silent | joint | 136 | 20 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2913 | 0.1242 |

## Card choices

Picks divided by offers. The [community reference](spirejoy/V8_FORK_RESULTS.md) covers standard solo A10 runs on v0.111.0. Survival affects the menus a policy sees. These figures are evaluation only.

| Reward menu | Community | binary | practice | parent | build_only | combat_only | survival | joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 42.6% (81/190) | 56.0% (130/232) | 54.8% (144/263) | 55.1% (146/265) | 54.8% (143/261) | 52.3% (139/266) | 58.4% (143/245) |
| Ironclad · Juggling | 11.1% (1571/14151) | 22.4% (41/183) | 18.0% (44/244) | 18.4% (47/256) | 20.3% (54/266) | 18.1% (46/254) | 14.9% (39/261) | 16.4% (43/262) |
| Ironclad · Stoke | 49.7% (2782/5602) | 44.8% (13/29) | 12.0% (6/50) | 13.8% (9/65) | 21.0% (13/62) | 17.5% (10/57) | 14.5% (9/62) | 21.8% (12/55) |
| Ironclad · Thrash | 39.7% (2213/5572) | 17.9% (7/39) | 28.9% (13/45) | 26.8% (22/82) | 22.4% (17/76) | 28.6% (20/70) | 20.5% (15/73) | 31.3% (21/67) |
| Ironclad · Skip | — | 24.5% (1597/6526) | 8.5% (666/7866) | 7.0% (617/8811) | 7.2% (639/8932) | 7.3% (630/8677) | 7.1% (622/8798) | 7.1% (626/8808) |
| Silent · Acrobatics | 45.0% (4977/11060) | 39.7% (73/184) | 52.7% (97/184) | 43.7% (97/222) | 41.6% (91/219) | 43.1% (91/211) | 42.7% (88/206) | 45.1% (97/215) |
| Silent · Adrenaline | 76.0% (3707/4877) | 38.9% (7/18) | 37.5% (9/24) | 45.9% (17/37) | 45.5% (15/33) | 51.4% (18/35) | 41.9% (13/31) | 46.2% (18/39) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 56.2% (9/16) | 55.0% (11/20) | 45.7% (16/35) | 46.9% (15/32) | 47.6% (20/42) | 41.7% (15/36) | 41.0% (16/39) |
| Silent · Envenom | 28.1% (1372/4886) | 41.7% (5/12) | 33.3% (7/21) | 47.1% (16/34) | 45.2% (14/31) | 40.0% (14/35) | 52.6% (20/38) | 42.9% (15/35) |
| Silent · Grand Finale | 3.7% (183/4907) | 19.0% (4/21) | 18.2% (6/33) | 24.1% (7/29) | 17.1% (7/41) | 21.9% (7/32) | 28.6% (10/35) | 29.3% (12/41) |
| Silent · Master Planner | 15.2% (736/4847) | 27.8% (5/18) | 17.9% (5/28) | 21.1% (8/38) | 19.5% (8/41) | 23.7% (9/38) | 15.8% (6/38) | 21.6% (8/37) |
| Silent · Prepared | 37.7% (12205/32390) | 38.4% (188/490) | 58.5% (329/562) | 55.2% (337/611) | 57.1% (351/615) | 55.0% (324/589) | 52.2% (310/594) | 56.8% (340/599) |
| Silent · Skip | — | 24.2% (1429/5898) | 7.0% (451/6463) | 9.7% (711/7354) | 10.0% (740/7388) | 9.5% (685/7220) | 10.6% (767/7224) | 10.1% (737/7278) |

## Local verification

Run under `spirejoy/` with local roll122 and roll122salt binaries, self-trained checkpoints, the local simulator and source run records. GitHub contains code and aggregate results. The local Apple Silicon package includes all seven policies and a replay runner. The live advisor remains unchanged.

~~~sh
uv run --locked python g128_data.py 7 train hold
uv run --locked --with torch python g128_train.py
uv run --locked --with torch python g128_audit.py
uv run --locked python g128_signal.py
uv run --locked --with torch python g128_alignment.py
uv run --locked --with torch python g128_replay.py 2
uv run --locked python g128_play.py 5 binary practice parent joint survival build_only combat_only
uv run --locked python g128_events.py 2 binary practice parent joint survival build_only combat_only report
uv run --locked python g128_scale.py joint parent survival report
uv run --locked python g128_grade.py 5
uv run --locked python g128_startup.py 4
uv run --locked --with torch python g128_report.py
uv run --locked --with torch python g128_release.py
~~~
