# SpireJoy · Scratch 99

SpireJoy studies how deck building and combat execution interact in Slay the Spire 2. One two-tower Transformer serves Ironclad and Silent. A separate rule-based reward model scores observed combat. No author-trained weights, human actions or human ratings enter optimization.

**Research checkpoint.** Across 17 configurations on 1,000 A10 openings per hero, there were no full-game victories. The share of enjoyable victories among wins is undefined. Full cleared Act 1 on 155 Ironclad and 70 Silent starts. Its matched control without the extra draft loss, Teach, cleared 207 and 87 respectively. The game assistant is unchanged.

**What changed in the policy?** In Full, the two heroes skipped 17.9% and 16.2% of reward menus. Teach skipped 5.5% and 6.1%. Uniform targets induced even more skipping. In four hero-by-act comparisons, the differences in selective skipping between the simulated-return and uniform targets all had intervals spanning zero. The experiment has yet to demonstrate that the policy recognizes a finished deck.

[Chinese report](spirejoy/GRAPH99.md) · [Protocol](spirejoy/GRAPH99_PLAN.md) · [Results](spirejoy/results/graph99.json) · [Policy checks](spirejoy/results/graph99-audit.json)

## Model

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
                   Shared Transformer block 1  ← combat transfer
                       ╱                           ╲
          Build Transformer block 2B       Combat Transformer block 2C
                       │                           │
                    RMSNorm                     RMSNorm
                       │                           │
         Score each legal build option     Score each legal combat action
               ╱             ╲                     │
        Take mass, skip    Rank cards        Search offset (4 trials)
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
              Assisted fights → teacher T=.30 → full KL + play-only KL
              KL updates token encoder + block 1 + combat block and head
              Reward menus → softmax of simulated outcomes, including skip
              Independent terminal JoyRM reads completed battle logs
~~~

Each bracket is a token. The model matches offered card IDs against the deck pool and supplies a normalized duplicate count. The directed knowledge graph adjusts the conditional distribution over offered cards and preserves skip probability. No action or named card earns a preference bonus.

[JoyRM](spirejoy/joyrm/settled30.py) computes an independent score from the completed battle record. Each component is capped at one. The terms measure peak effective turn damage, productive two-turn resource links, usable extra draws and repeat contributions from supported card instances. Deaths retain their score. The reward excludes remaining HP, deck size and skip frequency.

$$
J=\frac{1}{\max(1,N)}\sum_{b=1}^N (0.35 B_b +0.30 L_b+0.20 F_b+0.15 E_b)
$$

The shared network starts from reproducible random weights. The first 64 batches use $J/2$ as the terminal return. Batches 65–152 use $(J+W)/2$ with $W=1$ for a complete victory. PPO uses paired runs and forks over legal actions. Combat training also uses search distributions. A frozen build encoder scores routes and camps during the last 24 batches.

The [trainer](spirejoy/g99_train.py) restores batch 128 of the self-trained policy and runs 24 further batches. All 47 initial tensors were reproduced from the original random seed. Teacher temperature 0.30 applies to combat distillation in Teach, Flat and Full. PPO still samples and recomputes behavior probabilities at temperature 1. The combat teacher assigns probabilities to all legal actions, with a second loss conditional on playing a card.

The [draft bank](spirejoy/g99_bank.py) has 768 self-play menus. Each legal action gets three matched continuations under the same frozen policy. The two acts of a training opening stay in the same partition. The split holds back 24 of the 96 openings per hero for testing these labels. Older policies may have seen these starts. The independent evaluation always starts on floor one.

For each action, average $(J+W)/2$ over the three continuations to obtain $u_a$. Full learns a distribution $q=\operatorname{softmax}(u/0.015)$ across all legal options. The training loss adds $0.08\,\mathrm{CE}(q,\pi_{\mathrm{raw}})$ to the joint objective. Flat uses a uniform target with the same weight and data. The 9,318 continuations did not include a full win, so only J distinguished actions here. In a separate diagnostic from 151 restored Act 3 menus, all nine successful continuations came from one Ironclad opening. They are excluded from training and full-run results.

## A10 evaluation

Binary uses terminal victory alone. Practice uses the two-stage return and auxiliary training. Both end at batch 128. Fixed, Teach, Flat and Full share the same parent weights and training budget. Fixed uses temperature 1 for distillation. Off disables graph advice at inference, Chill lowers the combat sampling temperature to 0.30, and Full_net removes combat search. These three variants share Full's weights. Act columns count cleared acts. A joy win requires a full victory with $J \ge 0.70$. Mean J includes losses.


| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 57 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1800 | 0 |
| Ironclad | practice | 114 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2259 | 0 |
| Ironclad | fixed | 198 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2402 | 0 |
| Ironclad | teach | 207 | 12 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2416 | 0 |
| Ironclad | flat | 128 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2168 | 0 |
| Ironclad | full | 155 | 6 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2286 | 0 |
| Ironclad | off | 128 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2257 | 0 |
| Ironclad | chill | 175 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2323 | 0 |
| Ironclad | full_net | 17 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1902 | 0 |
| Silent | binary | 37 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2119 | 0 |
| Silent | practice | 72 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2764 | 0 |
| Silent | fixed | 105 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2865 | 0 |
| Silent | teach | 87 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2831 | 0 |
| Silent | flat | 79 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2588 | 0 |
| Silent | full | 70 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2750 | 0 |
| Silent | off | 74 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2742 | 0 |
| Silent | chill | 91 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2800 | 0 |
| Silent | full_net | 17 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2393 | 0 |

Disabling graph advice changed the top action on 2,501/7,563 Ironclad and 1,673/6,444 Silent menus reached by Full. Without that advice, replacing deck tokens changed the top action on 1/78 and 2/78 paired interventions. These tests measure sensitivity. They cannot establish independent understanding of card interactions.

[Menu and battle interventions](spirejoy/results/graph99-probes.json) · [Observed effects](spirejoy/results/graph99-full-receipts.json) · [Setup actions](spirejoy/results/graph99-followup.json)

## Reward-menu pick rates

[Community reference](spirejoy/V8_FORK_RESULTS.md) and [policy counts](spirejoy/results/graph99-choices.json) use offers as denominators. Skips use reward menus. The reference population and progression differ from the experiment. The graph targets v0.115.0 and the simulator targets v0.111.0. Unmapped interactions receive no graph adjustment.

| Card | Community | binary | practice | fixed | teach | flat | full | off |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 38.6% (78/202) | 58.2% (139/239) | 59.2% (148/250) | 54.9% (152/277) | 48.4% (107/221) | 56.0% (136/243) | 43.6% (106/243) |
| Juggling | 11.1% | 31.1% (52/167) | 23.5% (48/204) | 22.1% (52/235) | 19.1% (42/220) | 18.7% (39/209) | 13.3% (26/196) | 9.9% (19/191) |
| Stoke | 49.7% | 15.0% (3/20) | 28.6% (6/21) | 15.2% (7/46) | 14.3% (6/42) | 13.5% (5/37) | 24.3% (9/37) | 28.9% (11/38) |
| Thrash | 39.7% | 25.0% (5/20) | 33.3% (7/21) | 25.0% (12/48) | 30.8% (12/39) | 32.1% (9/28) | 32.6% (14/43) | 54.5% (18/33) |
| Ironclad skip | — | 24.2% (1483/6127) | 7.8% (565/7284) | 5.3% (429/8025) | 5.5% (452/8151) | 21.2% (1540/7270) | 17.9% (1357/7563) | 17.6% (1290/7333) |
| Acrobatics | 45.0% | 36.0% (68/189) | 54.4% (123/226) | 50.9% (118/232) | 54.0% (121/224) | 43.0% (95/221) | 46.3% (99/214) | 31.7% (69/218) |
| Adrenaline | 76.0% | 35.7% (5/14) | 50.0% (11/22) | 40.6% (13/32) | 52.0% (13/25) | 54.2% (13/24) | 42.9% (9/21) | 47.1% (8/17) |
| Corrosive Wave | 13.0% | 53.3% (8/15) | 45.0% (9/20) | 46.7% (14/30) | 50.0% (9/18) | 47.4% (9/19) | 50.0% (11/22) | 14.3% (2/14) |
| Envenom | 28.1% | 47.4% (9/19) | 51.6% (16/31) | 31.8% (7/22) | 40.0% (14/35) | 44.4% (16/36) | 63.6% (14/22) | 28.0% (7/25) |
| Grand Finale | 3.7% | 29.4% (5/17) | 31.6% (6/19) | 46.2% (12/26) | 48.0% (12/25) | 15.4% (4/26) | 52.6% (10/19) | 45.5% (10/22) |
| Master Planner | 15.2% | 33.3% (7/21) | 33.3% (7/21) | 20.7% (6/29) | 20.7% (6/29) | 18.8% (6/32) | 21.2% (7/33) | 17.9% (5/28) |
| Prepared | 37.7% | 34.3% (189/551) | 58.5% (344/588) | 55.0% (340/618) | 53.2% (312/587) | 41.9% (257/614) | 49.7% (291/586) | 42.4% (253/596) |
| Silent skip | — | 24.0% (1371/5701) | 6.2% (392/6324) | 6.5% (441/6778) | 6.1% (400/6597) | 21.4% (1396/6538) | 16.2% (1046/6444) | 16.0% (1040/6490) |

## Reproduction

Run from the spirejoy directory with the isolated simulator worktree, self-play banks, navigation model and self-trained checkpoints. The repository contains the source and aggregates. Exact replay requires generated local inputs. The local Apple Silicon research archive contains the inference weights and simulator. Its START.md documents the offline command.

~~~sh
uv run --locked python g98_runner.py
uv run --locked python g99_pilot.py
uv run --locked python g99_bank.py 6
uv run --locked python g99_late.py 2
for k in teach flat full
do
    uv run --locked --with torch python g99_train.py "$k" 4
done
uv run --locked python g99_eval.py 5 win64 joy64 binary practice fixed teach flat full off boost fixed_net teach_net full_net binary_cold cold teach_cold chill
for k in fixed flat full
do
    uv run --locked python g99_cases.py "$k" 4
done
uv run --locked --with torch python g99_audit.py
uv run --locked --with torch python g99_probes.py
uv run --locked --with torch python g99_followup.py 3
uv run --locked --with torch python g99_report.py
uv run --locked python g99_release.py
~~~
