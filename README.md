# SpireJoy · Scratch 104

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. The policy starts with random weights. It uses the project's simulator, public content features, directed graph and tactical search. No author policy weights, human choices or player ratings are used for training.

**Research status.** The main Full policy cleared Act 1 on 181 of 1,000 Ironclad starts and 92 of 1,000 Silent starts. It cleared Act 2 on nine and zero starts, respectively. Neither hero completed a run. The share of proxy joy wins among wins is undefined. The live advisor remains unchanged.

On matched offers, graph advice changed the highest-ranked card in 34 of 80 informative menus for each hero. There is no clear improvement in the unaided policy’s agreement with those rankings. Full drafted Master Planner on six runs. Three showed a subsequent play and one had a confirmed downstream trigger.

Restricting extra combat updates to the combat tower reduced the Ironclad’s skip probability by 5.24 percentage points on a fixed panel with the standard curriculum. Selecting more decisive training states increased action contrasts during training. Transfer to held-out Act 2 boss fights remains uncertain.

An additional inference experiment with the same weights and a different potion cost produced one Ironclad win in 1,000 runs. It scored just above the proxy threshold. None of 64 new policy streams reproduced that win on the same opening.


[Research report in Chinese](spirejoy/GRAPH104.md) · [Protocol](spirejoy/GRAPH104_PLAN.md) · [Training results](spirejoy/results/graph104.json) · [Card offers](spirejoy/results/graph104-choices.json) · [Combat evidence](spirejoy/results/graph104-followup.json)

## Architecture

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
                   Shared Transformer block 1
                       ╱                           ╲
          Build Transformer block 2B       Combat Transformer block 2C
                       │                           │
                    RMSNorm                     RMSNorm
                       │                           │
         Score each legal build option     Score each legal combat action
               ╱             ╲                     │
        Take mass, skip    Rank cards        Search offset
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
              Assisted fight wins → teacher T=1.0 → full KL + play-only KL
              Full + Private    KL updates block 2C, combat norm and head
              Hard + Control    KL also updates token encoder and block 1

 INDEPENDENT  [Battle 1] ... [Battle N] → effective burst, links, flow, reuse
 RULE JOYRM   One score J after the run. No policy weights or graph input.
              Batches 1–64       J / 2
              Batches 65–152    (J + run win) / 2
~~~


Each diagram row shows representative tokens in one decision. Every option receives a logit. The two heroes share parameters. Build and combat have different final blocks. A separately fitted map and camp policy stays frozen during the final updates. The graph uses current deck relationships to change the relative probabilities of offered cards. The total chance of taking a card stays fixed when the graph is toggled at a given menu.

## Training

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:152}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g97_joint.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL. [Training code](spirejoy/g104_train.py) · [Training-state sampling](spirejoy/g104_screen.py) · [Initialization check](spirejoy/results/graph103-origin.json)

| Actor | Training through batch 128 | Batches 129–152 | Combat distillation during extension |
| --- | --- | --- | --- |
| binary | Win-only terminal reward | None | — |
| practice | Two-stage objective | None | — |
| control | Practice checkpoint | Standard starts | Shared encoder and combat tower |
| private | Practice checkpoint | Standard starts | Combat tower only |
| hard | Practice checkpoint | Screened Act 2 fights | Shared encoder and combat tower |
| full | Practice checkpoint | Screened Act 2 fights | Combat tower only |

All four continuations share the same base weights and 24-batch budget. Screening tests two streams per legal action and selects training positions where moves can change the battle outcome. This costs 3,716 additional simulations shared by Hard and Full. Screening outcomes are excluded from the learning targets.

## A10 evaluation

Each row uses the same 1,000 held-out starts per hero. A proxy joy win requires winning the run with $J\geq0.70$. The target is above 70% of wins and a higher frequency per start than Binary. A dash indicates a zero denominator. The win share of proxy joy has no human calibration.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 55 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1836 | 0 |
| Ironclad | practice | 136 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2260 | 0 |
| Ironclad | control | 163 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2334 | 0 |
| Ironclad | private | 183 | 6 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2366 | 0 |
| Ironclad | hard | 171 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2360 | 0 |
| Ironclad | full | 181 | 9 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2360 | 0 |
| Ironclad | control_net | 21 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1859 | 0 |
| Ironclad | private_net | 12 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1798 | 0 |
| Ironclad | hard_net | 12 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1880 | 0 |
| Ironclad | full_net | 6 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1729 | 0 |
| Ironclad | stock | 222 | 17 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2469 | 0 |
| Ironclad | saving | 248 | 15 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2493 | 0 |
| Ironclad | off | 160 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2339 | 0 |
| Ironclad | boost | 177 | 9 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2342 | 0 |
| Silent | binary | 27 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2068 | 0 |
| Silent | practice | 37 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2644 | 0 |
| Silent | control | 84 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2862 | 0 |
| Silent | private | 75 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2776 | 0 |
| Silent | hard | 81 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2828 | 0 |
| Silent | full | 92 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2779 | 0 |
| Silent | control_net | 3 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2344 | 0 |
| Silent | private_net | 3 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2222 | 0 |
| Silent | hard_net | 2 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2259 | 0 |
| Silent | full_net | 1 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2098 | 0 |
| Silent | stock | 115 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2960 | 0 |
| Silent | saving | 124 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2842 | 0 |
| Silent | off | 88 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2757 | 0 |
| Silent | boost | 94 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2752 | 0 |


Suffix `_net` disables combat search. Off and Boost scale the Full graph to zero and four times its usual strength. Stock and Saving apply lower combat temperature and adjusted potion planning costs to Control and Full. The effects are also [tested separately](spirejoy/results/graph104-temperature.json).

### Additional inference settings

The two exploratory settings below keep Full's weights fixed. Cold changes combat temperature alone. Potions changes the potion cost in search alone. Each cell uses 1,000 starts. These starts are reused across settings.

| Hero | Setting | Act 1 | Act 2 | Won | Proxy joy wins | Mean J |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Cold | 192 | 10 | 0 | 0 | 0.2390 |
| Silent | Cold | 77 | 3 | 0 | 0 | 0.2820 |
| Ironclad | Potions | 198 | 6 | 1 | 1 | 0.2413 |
| Silent | Potions | 94 | 1 | 0 | 0 | 0.2793 |

[The single verified win](spirejoy/results/graph104-wins.json) scored 0.7021. The same opening with 64 new policy streams produced no repeat win in each of Full, Cold, Potions and Saving. A single observation cannot establish the target or attribute a win to potion planning.

## Offer-conditioned pick rates

Each cell shows selections divided by offers. Skip uses all reward menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) and agent runs have different distributions of game progression and player skill. Rare card rates have small denominators. [Graph checks](spirejoy/results/graph104-audit.json) · [Context at pickup](spirejoy/results/graph104-context.json) · [Act 2 restarts](spirejoy/results/graph104-rooms.json)

| Card | Community | binary | practice | control | private | hard | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 31.9% (60/188) | 52.3% (126/241) | 61.4% (151/246) | 58.2% (142/244) | 59.7% (139/233) | 64.0% (158/247) | 53.8% (121/225) | 63.9% (154/241) |
| Juggling | 11.1% | 23.6% (41/174) | 18.3% (37/202) | 15.9% (35/220) | 17.2% (40/232) | 16.9% (39/231) | 15.5% (36/232) | 15.7% (33/210) | 19.5% (45/231) |
| Stoke | 49.7% | 25.9% (7/27) | 28.9% (11/38) | 36.1% (13/36) | 20.8% (11/53) | 29.3% (12/41) | 40.5% (17/42) | 32.5% (13/40) | 28.9% (13/45) |
| Thrash | 39.7% | 7.4% (2/27) | 31.7% (13/41) | 13.5% (7/52) | 22.7% (10/44) | 22.2% (10/45) | 11.4% (5/44) | 22.0% (9/41) | 13.3% (6/45) |
| Ironclad skip | — | 24.6% (1544/6280) | 8.1% (596/7353) | 9.9% (754/7619) | 5.3% (418/7851) | 10.4% (799/7672) | 6.0% (473/7864) | 6.3% (480/7629) | 6.0% (475/7873) |
| Acrobatics | 45.0% | 36.2% (64/177) | 50.3% (87/173) | 52.5% (106/202) | 53.3% (104/195) | 48.4% (92/190) | 45.6% (83/182) | 37.4% (68/182) | 57.5% (107/186) |
| Adrenaline | 76.0% | 58.3% (7/12) | 42.9% (6/14) | 52.6% (10/19) | 44.4% (8/18) | 46.7% (7/15) | 42.9% (12/28) | 50.0% (14/28) | 27.6% (8/29) |
| Corrosive Wave | 13.0% | 28.6% (6/21) | 45.5% (10/22) | 47.4% (9/19) | 46.2% (12/26) | 44.4% (8/18) | 57.1% (16/28) | 37.0% (10/27) | 50.0% (12/24) |
| Envenom | 28.1% | 40.9% (9/22) | 21.7% (5/23) | 32.3% (10/31) | 36.7% (11/30) | 38.7% (12/31) | 29.0% (9/31) | 5.9% (2/34) | 46.9% (15/32) |
| Grand Finale | 3.7% | 18.8% (3/16) | 27.6% (8/29) | 20.0% (6/30) | 13.8% (4/29) | 17.1% (6/35) | 12.5% (4/32) | 32.1% (9/28) | 28.6% (8/28) |
| Master Planner | 15.2% | 31.2% (5/16) | 20.0% (3/15) | 15.4% (4/26) | 23.3% (7/30) | 24.1% (7/29) | 22.2% (6/27) | 9.7% (3/31) | 18.2% (4/22) |
| Prepared | 37.7% | 32.6% (169/519) | 58.2% (315/541) | 61.7% (360/583) | 56.5% (328/581) | 63.8% (358/561) | 55.9% (324/580) | 51.4% (305/593) | 53.6% (309/577) |
| Silent skip | — | 23.9% (1314/5494) | 6.5% (383/5909) | 5.0% (331/6641) | 7.1% (457/6446) | 6.8% (432/6336) | 5.4% (353/6551) | 5.8% (377/6556) | 5.1% (333/6562) |


## Reproduction

These commands run from `spirejoy/` in a prepared research workspace. Git contains code and aggregates. Full reproduction also requires the local simulator build, content tables, frozen self-play archives and self-trained parent checkpoints. The offline Apple Silicon bundle contains the executable and exported actors, with usage in START.md. No game files are changed.

~~~sh
mkdir -p runs/g104
uv run --locked python g104_screen.py 4
for arm in private hard full
do
  uv run --locked --with torch python g104_train.py "$arm" 5
done
uv run --locked python g104_eval.py 5 binary practice control private hard full control_net private_net hard_net full_net off boost stock saving
for arm in cold potions
do
  uv run --locked python g104_temperature.py "$arm" 3
done
uv run --locked --with torch python g104_temperature.py report
uv run --locked --with torch python g104_audit.py 4
uv run --locked python g104_context.py
uv run --locked python g104_late.py 2
uv run --locked python g104_rooms.py 4
for arm in control private hard full
do
  uv run --locked python g104_cases.py "$arm" 4
done
uv run --locked --with torch python g104_followup.py 3
uv run --locked --with torch python g104_report.py
uv run --locked python g104_wins.py 4
uv run --locked python g104_release.py
~~~
