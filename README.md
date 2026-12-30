# SpireJoy · Scratch 98

SpireJoy studies how deck building and combat execution interact in Slay the Spire 2. A single policy serves Ironclad and Silent. A separate rule-based model scores observed combat. Human card choices and annotations are excluded from optimization.

**Research checkpoint.** All 47 initial state tensors were reproduced from the random seed. The win-only objective supplied no effective updates in the first 64 batches. Joy pretraining produced 128 main updates. At batch 128, the two-stage system cleared Act 1 on 124 Ironclad and 55 Silent starts out of 1,000 each. The win-only controls cleared 64 and 28 respectively. Auxiliary training differs in the second stage. The experiment cannot attribute the whole gap to terminal reward design.

Full cleared Act 1 on 194 Ironclad and 111 Silent runs, then Act 2 on 5 and 2 runs, respectively. Neither hero cleared the game. Joy wins per victory remain undefined. The checkpoint is intended for offline research. The live assistant is unchanged.

Disabling combat search reduced those Act 1 counts to 13 and 9. Disabling graph bias changed the top recommendation on 2,718 of 7,954 Ironclad menus and 1,897 of 6,752 Silent menus. Correcting duplicate counts alone rarely changed sampled picks. Deck sizes increased at matched early rewards. The [skip audit](spirejoy/results/graph98-skip.json) found that 635 of 639 eligible pretraining menus came from Act 1. Later decisions need more coverage.

[Results and diagnostic tables in Chinese](spirejoy/GRAPH98.md) · [Experimental design](spirejoy/GRAPH98_PLAN.md) · [Policy checks](spirejoy/results/graph98-audit.json) · [Machine-readable results](spirejoy/results/graph98.json)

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
              Assisted fights → all-action KL + conditional play KL
              KL updates token encoder + block 1 + combat block and head
              Combat-only practice → pairwise ranking from legal continuations
              Independent terminal JoyRM reads completed battle logs
~~~

Each bracket is a token. The model matches offered card IDs against the deck pool and supplies a normalized duplicate count. The directed knowledge graph adjusts the conditional distribution over offered cards and preserves skip probability. No action or named card earns a preference bonus.

[JoyRM](spirejoy/joyrm/settled30.py) computes an independent score from the completed battle record. Each component is capped at one. The terms measure peak effective turn damage, productive two-turn resource links, usable extra draws and repeat contributions from supported card instances. Deaths retain their score. The reward excludes remaining HP, deck size and skip frequency.

$$
J=\frac{1}{\max(1,N)}\sum_{b=1}^N (0.35 B_b +0.30 L_b+0.20 F_b+0.15 E_b)
$$

The shared network starts from reproducible random weights. The first 64 batches use $J/2$ as the terminal return. Batches 65–152 use $(J+W)/2$ with $W=1$ for a complete victory. PPO uses paired runs and forks over legal actions. Combat training also uses search distributions. A frozen build encoder scores routes and camps during the last 24 batches.

[Extra practice](spirejoy/g98_train.py) ranks legal combat actions by mean fight completion and fight score over three matched continuations. It trains the shared encoder and combat layers. Early and Full use identical budgets of 192 additional updates, respectively targeting Act 1 and Act 2. [Practice coverage and transfer](spirejoy/results/graph98-fights.json) report measurements on held-out openings from the same self-play bank. Independent evaluation starts on floor one.

## A10 results

1,000 paired starts per hero per configuration. All variants share the same 2,000 hero-opening pairs. A proxy joy win requires a complete victory with $J\ge0.70$. A dash indicates zero victories. Scores are rule-based proxies without human validation.

| Hero | Policy | Act 1 clears | Act 2 clears | Wins | Joy wins | Joy / wins | Mean J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | start | 72 | 0 | 0 | 0 | — | 0.1850 |
| Ironclad | win64 | 72 | 0 | 0 | 0 | — | 0.1850 |
| Ironclad | joy64 | 84 | 1 | 0 | 0 | — | 0.2018 |
| Ironclad | binary | 64 | 0 | 0 | 0 | — | 0.1850 |
| Ironclad | practice | 124 | 1 | 0 | 0 | — | 0.2226 |
| Ironclad | bridge | 207 | 12 | 0 | 0 | — | 0.2385 |
| Ironclad | terminal | 194 | 8 | 0 | 0 | — | 0.2341 |
| Ironclad | patched | 194 | 8 | 0 | 0 | — | 0.2340 |
| Ironclad | fixed | 198 | 11 | 0 | 0 | — | 0.2328 |
| Ironclad | revert | 198 | 11 | 0 | 0 | — | 0.2329 |
| Ironclad | early | 202 | 4 | 0 | 0 | — | 0.2329 |
| Ironclad | full | 194 | 5 | 0 | 0 | — | 0.2383 |
| Ironclad | off | 167 | 2 | 0 | 0 | — | 0.2358 |
| Ironclad | boost | 195 | 8 | 0 | 0 | — | 0.2343 |
| Ironclad | fixed_net | 17 | 0 | 0 | 0 | — | 0.1861 |
| Ironclad | full_net | 13 | 0 | 0 | 0 | — | 0.1870 |
| Silent | start | 27 | 0 | 0 | 0 | — | 0.2078 |
| Silent | win64 | 27 | 0 | 0 | 0 | — | 0.2078 |
| Silent | joy64 | 43 | 0 | 0 | 0 | — | 0.2297 |
| Silent | binary | 28 | 0 | 0 | 0 | — | 0.2093 |
| Silent | practice | 55 | 2 | 0 | 0 | — | 0.2659 |
| Silent | bridge | 82 | 0 | 0 | 0 | — | 0.2774 |
| Silent | terminal | 90 | 0 | 0 | 0 | — | 0.2808 |
| Silent | patched | 90 | 0 | 0 | 0 | — | 0.2808 |
| Silent | fixed | 112 | 1 | 0 | 0 | — | 0.2850 |
| Silent | revert | 112 | 1 | 0 | 0 | — | 0.2850 |
| Silent | early | 80 | 1 | 0 | 0 | — | 0.2784 |
| Silent | full | 111 | 2 | 0 | 0 | — | 0.2836 |
| Silent | off | 102 | 1 | 0 | 0 | — | 0.2806 |
| Silent | boost | 106 | 2 | 0 | 0 | — | 0.2806 |
| Silent | fixed_net | 7 | 0 | 0 | 0 | — | 0.2434 |
| Silent | full_net | 9 | 0 | 0 | 0 | — | 0.2360 |

Start is the random network with search and graph assistance. Win64 and Binary use a win-only terminal objective for 64 and 128 batches. Joy64 and Practice are the two training checkpoints at batches 64 and 128. Bridge is a navigation control. Terminal uses a frozen route and camp ranker fitted on terminal returns. Fixed corrects the candidate count feature. Patched and Revert switch that correction on or off at inference only. Off and Boost remove or quadruple graph bias in Full. The net suffix disables combat search.

## Reward-menu pick rates

[Community reference](spirejoy/V8_FORK_RESULTS.md) and [simulation counts](spirejoy/results/graph98-choices.json) use offers as denominators. Skips use reward menus. The reference population and progression differ from the experiment. The graph targets v0.115.0 and the simulator targets v0.111.0. Unmapped interactions receive no graph adjustment.

| Card | Community | Win only | Joy 64 | Joint 128 | Full | Graph off |
| --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 35.9% (65/181) | 51.7% (104/201) | 52.6% (122/232) | 54.7% (139/254) | 40.1% (95/237) |
| Juggling | 11.1% | 27.9% (57/204) | 17.5% (39/223) | 16.5% (38/231) | 24.5% (60/245) | 16.9% (40/237) |
| Stoke | 49.7% | 25.8% (8/31) | 31.0% (9/29) | 16.7% (5/30) | 15.2% (7/46) | 27.8% (10/36) |
| Thrash | 39.7% | 23.8% (5/21) | 25.0% (5/20) | 17.1% (6/35) | 20.0% (8/40) | 54.8% (17/31) |
| Ironclad skip | — | 24.6% (1531/6235) | 10.0% (652/6515) | 8.0% (574/7182) | 5.7% (455/7954) | 5.7% (438/7689) |
| Acrobatics | 45.0% | 41.7% (73/175) | 37.6% (67/178) | 47.1% (80/170) | 52.6% (112/213) | 27.0% (55/204) |
| Adrenaline | 76.0% | 25.0% (4/16) | 38.9% (7/18) | 63.2% (12/19) | 52.9% (18/34) | 60.6% (20/33) |
| Corrosive Wave | 13.0% | 53.3% (8/15) | 58.8% (10/17) | 44.8% (13/29) | 46.9% (15/32) | 38.5% (10/26) |
| Envenom | 28.1% | 38.1% (8/21) | 27.8% (5/18) | 43.5% (10/23) | 57.6% (19/33) | 28.1% (9/32) |
| Grand Finale | 3.7% | 21.4% (3/14) | 9.1% (1/11) | 6.2% (1/16) | 25.7% (9/35) | 35.7% (10/28) |
| Master Planner | 15.2% | 27.8% (5/18) | 20.8% (5/24) | 25.0% (6/24) | 16.7% (5/30) | 19.4% (6/31) |
| Prepared | 37.7% | 32.6% (168/516) | 44.9% (243/541) | 58.3% (342/587) | 55.6% (342/615) | 50.6% (301/595) |
| Silent skip | — | 24.1% (1330/5529) | 9.7% (558/5736) | 6.5% (390/5998) | 5.6% (378/6752) | 5.8% (388/6722) |

[Input interventions](spirejoy/results/graph98-context.json) · [Natural card use](spirejoy/results/graph98-full-receipts.json) · [Post-pick continuations](spirejoy/results/graph98-followup.json)

## Reproduction

Run inside `spirejoy` with the isolated simulator worktree, self-play banks, self-trained checkpoints and navigation models. Public files contain code and aggregates. Exact reproduction requires the local generated inputs. The offline Apple Silicon macOS archive includes trained inference weights and a replay executable.

~~~sh
uv run --locked python g98_runner.py
uv run --locked python g98_bank.py 6
for k in terminal fixed early full
do
    uv run --locked --with torch python g98_train.py "$k" 4
done
uv run --locked python g98_stages.py 3
uv run --locked python g98_skip.py
uv run --locked python g98_eval.py 5 binary practice bridge terminal fixed early full off boost full_net fixed_net patched revert
for k in practice terminal fixed early full
do
    uv run --locked python g98_cases.py "$k" 4
done
for task in audit context fights followup report release
do
    uv run --locked --with torch python "g98_${task}.py" 3
done
~~~
