# SpireJoy · Scratch 107

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. The policy starts with random weights. It uses the project's simulator, public content features, directed graph and tactical search. No author policy weights, human choices or player ratings are used for training.

**Research checkpoint only.** The long-search policy cleared Act 1 on 172/1,000 Ironclad starts and 101/1,000 Silent starts. The matched control cleared 193 and 93. No policy won a run across the 15 configurations evaluated on those same starts, so the fraction of wins meeting the joy threshold is undefined. The model has no live deployment.

[Matched execution probes](spirejoy/results/graph107-setup.json) separate drawing an enabled card from having a compatible action and realizing a benefit. A [second branch test](spirejoy/results/graph107-follow.json) found 13 automatic defensive plays in 16 continuations across two hands. They supplied 70 block in total, with no subsequent damage blocked in those turns. These selected examples are diagnostics only.

[Research report in Chinese](spirejoy/GRAPH107.md) · [Protocol](spirejoy/GRAPH107_PLAN.md) · [Evaluation results](spirejoy/results/graph107.json) · [Card offers](spirejoy/results/graph107-choices.json) · [Combat evidence](spirejoy/results/graph107-full-receipts.json)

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
              Each arm also fits 96 batches from fixed self-play
              Online search scores 4 first-turn routes per legal action
              Control keeps 1 now, Local and Full keep 4 for 3 or 6 turns
              All KL steps update shared layers and combat-only weights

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

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g97_joint.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL. [Training code](spirejoy/g107_train.py) · [Training-state sampling](spirejoy/g106_bank.py) · [Initialization check](spirejoy/results/graph103-origin.json)

| Actor | Starting weights | Updates |
| --- | --- | --- |
| binary | Random | 128 batches of win-only terminal reward |
| practice | Same random weights | 64 batches of joy, then 64 of joy and winning |
| control | Practice | 24 joint batches, keep the best immediate route then extend it |
| local | Practice | 24 joint batches, extend each of four routes for three turns |
| full | Practice | 24 joint batches, extend each of four routes for six turns |

Every sampled draft root gets four streams per legal action. Each sampled combat action gets one. Each batch has 16 paired starts, 48 distillation updates on successful online battles and 96 updates on the same stratified archive, including defeats. Each archive update uses 16 decisions per hero and act group (first or later). The [held-out test](spirejoy/results/graph107-fidelity.json) compares network scores with one common reference search distribution at temperature one and weights openings equally.

[Online search](spirejoy/g107_runner.py) simulates three hidden-order worlds per legal action and discounts each additional turn by 0.65. The two delayed variants score entire routes before selecting a maximum. They also remove the control’s clipping of the future term. Only their mutual comparison isolates the change in depth. The maximum number of simulated turns per action per world is 16, 16 and 28, respectively.

## A10 evaluation

Each row uses the same 1,000 fresh starts per hero without resets. Act columns count clears. The joy-win proxy requires a run victory and mean $J\ge0.70$. A dash indicates an undefined fraction. Caps count as failures. No human joy ratings are estimated. The training simulator uses v0.111.0 and the graph targets v0.115.0. Unmapped relations provide no bonus.

A suffix of `_net` disables tactical search. Front uses Control weights with Full search. Back uses Full weights with Control search. Off and Boost set Full’s graph coefficient to zero and four respectively. Stock, Extra and Saving change combat temperature and potion cost in search for Control, Local and Full respectively.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 57 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1837 | 0 |
| Ironclad | practice | 145 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2262 | 0 |
| Ironclad | control | 193 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2353 | 0 |
| Ironclad | local | 162 | 13 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2335 | 0 |
| Ironclad | full | 172 | 6 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2344 | 0 |
| Ironclad | control_net | 22 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1849 | 0 |
| Ironclad | local_net | 27 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1864 | 0 |
| Ironclad | full_net | 20 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1869 | 0 |
| Ironclad | stock | 218 | 9 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2401 | 0 |
| Ironclad | saving | 203 | 10 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2406 | 0 |
| Ironclad | extra | 188 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2389 | 0 |
| Ironclad | back | 189 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2377 | 0 |
| Ironclad | front | 161 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2283 | 0 |
| Ironclad | off | 155 | 6 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2306 | 0 |
| Ironclad | boost | 163 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2308 | 0 |
| Silent | binary | 26 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2090 | 0 |
| Silent | practice | 53 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2689 | 0 |
| Silent | control | 93 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2771 | 0 |
| Silent | local | 74 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2711 | 0 |
| Silent | full | 101 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2792 | 0 |
| Silent | control_net | 9 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2203 | 0 |
| Silent | local_net | 5 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2240 | 0 |
| Silent | full_net | 7 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2287 | 0 |
| Silent | stock | 140 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2890 | 0 |
| Silent | saving | 110 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2923 | 0 |
| Silent | extra | 92 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2848 | 0 |
| Silent | back | 88 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2846 | 0 |
| Silent | front | 98 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2750 | 0 |
| Silent | off | 79 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2803 | 0 |
| Silent | boost | 108 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2759 | 0 |

[Training provenance and fork signals](spirejoy/results/graph107-training.json) · [Unseen combat starts](spirejoy/results/graph107-transfer.json) · [Policy checks](spirejoy/results/graph107-audit.json)

## Offer-conditioned pick rates

Each entry gives the percentage and the corresponding pick and offer counts. Skip uses all reward menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) is descriptive only. Survival, progression and the opportunities to see rare cards differ. [Graph context and follow-up](spirejoy/results/graph107-choices.json) · [Observed usage](spirejoy/results/graph107-usage.json)

| Card | Community | binary | practice | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 31.7% (59/186) | 52.0% (118/227) | 49.4% (120/243) | 63.0% (136/216) | 52.6% (121/230) | 40.9% (95/232) | 50.9% (119/234) |
| Juggling | 11.1% | 21.3% (37/174) | 18.8% (43/229) | 19.5% (46/236) | 21.3% (48/225) | 16.2% (39/240) | 9.8% (22/225) | 22.8% (54/237) |
| Stoke | 49.7% | 13.3% (2/15) | 19.0% (8/42) | 22.0% (11/50) | 20.0% (10/50) | 25.6% (10/39) | 14.3% (5/35) | 24.3% (9/37) |
| Thrash | 39.7% | 15.8% (3/19) | 19.5% (8/41) | 36.0% (18/50) | 28.6% (12/42) | 25.6% (11/43) | 41.9% (18/43) | 35.9% (14/39) |
| Ironclad skip | — | 24.7% (1520/6150) | 8.5% (614/7247) | 7.4% (577/7778) | 9.4% (710/7574) | 8.9% (682/7626) | 9.1% (694/7603) | 9.1% (691/7592) |
| Acrobatics | 45.0% | 33.9% (58/171) | 52.2% (106/203) | 47.6% (98/206) | 52.7% (99/188) | 48.6% (101/208) | 41.4% (82/198) | 47.4% (100/211) |
| Adrenaline | 76.0% | 8.3% (1/12) | 61.9% (13/21) | 45.7% (16/35) | 43.5% (10/23) | 56.8% (21/37) | 76.0% (19/25) | 50.0% (20/40) |
| Corrosive Wave | 13.0% | 9.1% (1/11) | 47.8% (11/23) | 48.0% (12/25) | 53.8% (7/13) | 63.0% (17/27) | 42.9% (9/21) | 63.3% (19/30) |
| Envenom | 28.1% | 37.5% (3/8) | 35.3% (6/17) | 25.0% (4/16) | 66.7% (12/18) | 27.3% (6/22) | 17.6% (3/17) | 38.5% (10/26) |
| Grand Finale | 3.7% | 8.3% (1/12) | 19.0% (4/21) | 21.7% (5/23) | 25.0% (5/20) | 24.0% (6/25) | 28.6% (8/28) | 36.4% (8/22) |
| Master Planner | 15.2% | 42.9% (6/14) | 39.3% (11/28) | 42.9% (12/28) | 41.7% (10/24) | 48.1% (13/27) | 10.0% (3/30) | 48.1% (13/27) |
| Prepared | 37.7% | 34.1% (163/478) | 60.5% (326/539) | 62.1% (341/549) | 62.5% (335/536) | 59.0% (341/578) | 52.7% (290/550) | 57.9% (331/572) |
| Silent skip | — | 24.0% (1331/5539) | 6.1% (372/6091) | 4.2% (279/6570) | 5.4% (335/6254) | 6.1% (400/6513) | 5.9% (381/6419) | 6.3% (417/6579) |

## Reproduction

Run these commands from `spirejoy/` in the prepared research workspace. This repository contains code and aggregates. Rerunning training also requires local simulator builds, content tables, self-play archives and self-trained parent checkpoints. The control, frozen archive, room panel and retrospective probe require the local Scratch 106 files. Use the same pinned build and offline dependencies as the research workspace. The Apple Silicon research bundle contains exported actors and an offline runner with usage in START.md. No deployed game assistant is changed.

~~~sh
mkdir -p runs/g107
uv run --locked python g107_runner.py
uv run --locked python g107_legal.py
uv run --locked python g107_dev.py 4
uv run --locked python g107_setup.py
uv run --locked python g107_follow.py
for arm in local full
do
  uv run --locked --with torch python g107_train.py "$arm" 4
done
uv run --locked python g107_eval.py 4 binary practice control control_net stock front
uv run --locked python g107_eval.py 4 local local_net extra full full_net back off boost saving
uv run --locked --with torch python g107_proof.py
uv run --locked --with torch python g107_fidelity.py
uv run --locked --with torch python g107_audit.py 2
uv run --locked python g107_transfer.py 2
for arm in control local full
do
  uv run --locked python g107_receipts.py "$arm" 3
done
uv run --locked --with torch python g107_report.py
uv run --locked python g107_repeat.py 4
uv run --locked python g107_checkpoint.py 3
uv run --locked python g107_release.py
~~~
