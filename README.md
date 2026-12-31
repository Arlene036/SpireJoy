# SpireJoy · Scratch 106

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. The policy starts with random weights. It uses the project's simulator, public content features, directed graph and tactical search. No author policy weights, human choices or player ratings are used for training.

**Research checkpoint.** Full cleared 1 of 1,000 fresh Ironclad runs and 0 of 1,000 Silent runs. The sole Full win scored 0.463 on the rule proxy, below 0.70. Neither hero beat the win-only reference on joy wins per start. The Silent’s joy share among wins is undefined. All 16 configurations reuse the same openings.

**What transferred?** On 99,213 held-out combat decisions, averaging within each opening first, Full agreed with the frozen search teacher’s top action on 76.7% for Ironclad and 76.6% for Silent. Local reached 66.1% and 64.3%. The teacher uses the search configuration that generated Full’s training archive. Agreement does not establish stronger independent play. At a fixed floor-45 entry from the Ironclad win, Full won 13 of 32 continuations with search and none without it. [Combat errors](spirejoy/results/graph106-errors.json) · [Full-run repeats](spirejoy/results/graph106-wins.json) · [Fixed entries](spirejoy/results/graph106-checkpoints.json)

**Deck construction.** Removing the graph changed a pick in 825 of 1,000 Ironclad runs and 744 of 1,000 Silent runs. With its graph disabled, the network showed no clear gain in pairwise agreement with graph rankings after the extra batches. Full took Master Planner in five runs and drew it in all five. It never played it across 60 recorded multi-option opportunities. This is a small observational sample. [Card and combat evidence](spirejoy/results/graph106-full-receipts.json)

[Research report in Chinese](spirejoy/GRAPH106.md) · [Protocol](spirejoy/GRAPH106_PLAN.md) · [Evaluation results](spirejoy/results/graph106.json) · [Card offers](spirejoy/results/graph106-choices.json) · [Combat evidence](spirejoy/results/graph106-full-receipts.json)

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
              Local + Full      Same KL, 96 more steps per batch
              Local uses current states, Full uses frozen self-play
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

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g97_joint.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL. [Training code](spirejoy/g106_train.py) · [Training-state sampling](spirejoy/g106_bank.py) · [Initialization check](spirejoy/results/graph103-origin.json)

| Actor | Starting weights | Updates |
| --- | --- | --- |
| binary | Random | 128 batches of win-only terminal reward |
| practice | Same random weights | 64 batches of joy, then 64 of joy and winning |
| control | Practice | 24 joint batches with 48 search distillation steps each |
| local | Practice | Control schedule plus 96 steps per batch from that batch’s assisted battles |
| full | Practice | Control schedule plus 96 steps per batch from frozen self-play |

At a sampled draft fork each legal action has four streams. Combat forks use one per action. Each continuation has 16 paired starting points per batch. The base distillation objective uses cleared battles. Both extensions include failed fights. Full samples 16 states per hero and act group (Act 1 or later) per step. We recover pre-temperature teacher logits and fit distributions over legal actions. Local and Full have equal update counts. Full also uses extra simulations, a different search configuration and a frozen teacher. The [held-out probe](spirejoy/results/graph106-fidelity.json) uses equal weights per opening. Better agreement with search need not improve free play.

## A10 evaluation

Each row uses the same 1,000 fresh starts per hero without resets. Act columns count clears. The joy-win proxy requires a run victory and mean $J\ge0.70$. A dash indicates an undefined fraction. Caps count as failures. No human joy ratings are estimated. The training simulator uses v0.111.0 and the graph targets v0.115.0. Unmapped relations provide no bonus.

A suffix of `_net` disables tactical search. The prefix `cold_` reduces combat temperature to 0.30. Off and Boost set Full’s graph coefficient to zero and four respectively. Stock, Extra and Saving change combat temperature and potion cost in search for Control, Local and Full respectively.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 55 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1785 | 0 |
| Ironclad | practice | 118 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2210 | 0 |
| Ironclad | control | 176 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2372 | 0 |
| Ironclad | local | 169 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2277 | 0 |
| Ironclad | full | 188 | 6 | 0.1% (1/1000) | 0.0% (0/1000) | 0.0% (0/1) | 0.2327 | 0 |
| Ironclad | control_net | 21 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1861 | 0 |
| Ironclad | local_net | 27 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1842 | 0 |
| Ironclad | full_net | 20 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1811 | 0 |
| Ironclad | stock | 218 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2377 | 0 |
| Ironclad | saving | 247 | 12 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2447 | 0 |
| Ironclad | extra | 182 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2290 | 0 |
| Ironclad | cold_control_net | 40 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1974 | 0 |
| Ironclad | cold_local_net | 31 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1902 | 0 |
| Ironclad | cold_full_net | 47 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1968 | 0 |
| Ironclad | off | 151 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2310 | 0 |
| Ironclad | boost | 201 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2327 | 0 |
| Silent | binary | 30 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2106 | 0 |
| Silent | practice | 48 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2645 | 0 |
| Silent | control | 82 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2868 | 0 |
| Silent | local | 83 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2772 | 0 |
| Silent | full | 95 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2766 | 0 |
| Silent | control_net | 3 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2299 | 0 |
| Silent | local_net | 3 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2288 | 0 |
| Silent | full_net | 1 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2243 | 0 |
| Silent | stock | 123 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2981 | 0 |
| Silent | saving | 121 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2859 | 0 |
| Silent | extra | 112 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2832 | 0 |
| Silent | cold_control_net | 17 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2517 | 0 |
| Silent | cold_local_net | 8 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2343 | 0 |
| Silent | cold_full_net | 18 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2452 | 0 |
| Silent | off | 86 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2764 | 0 |
| Silent | boost | 104 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2776 | 0 |

[Training provenance and fork signals](spirejoy/results/graph106-training.json) · [Unseen combat starts](spirejoy/results/graph106-transfer.json) · [Policy checks](spirejoy/results/graph106-audit.json)

## Offer-conditioned pick rates

Each entry gives the percentage and the corresponding pick and offer counts. Skip uses all reward menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) is descriptive only. Survival, progression and the opportunities to see rare cards differ. [Graph context and follow-up](spirejoy/results/graph106-choices.json) · [Observed usage](spirejoy/results/graph106-usage.json)

| Card | Community | binary | practice | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 29.5% (51/173) | 57.3% (125/218) | 60.3% (138/229) | 53.2% (118/222) | 48.6% (119/245) | 32.8% (75/229) | 52.0% (128/246) |
| Juggling | 11.1% | 22.7% (40/176) | 15.9% (36/226) | 14.9% (38/255) | 21.2% (47/222) | 15.1% (36/238) | 13.2% (30/227) | 19.3% (48/249) |
| Stoke | 49.7% | 12.5% (3/24) | 21.2% (7/33) | 37.5% (18/48) | 15.6% (5/32) | 27.0% (10/37) | 21.9% (7/32) | 19.5% (8/41) |
| Thrash | 39.7% | 18.5% (5/27) | 32.7% (16/49) | 37.0% (17/46) | 30.8% (16/52) | 22.2% (10/45) | 39.5% (15/38) | 12.0% (6/50) |
| Ironclad skip | — | 23.6% (1431/6074) | 7.5% (542/7208) | 9.8% (763/7783) | 11.8% (882/7451) | 7.3% (574/7899) | 6.8% (519/7580) | 7.4% (592/7957) |
| Acrobatics | 45.0% | 34.2% (54/158) | 47.4% (83/175) | 50.0% (90/180) | 44.1% (83/188) | 51.4% (107/208) | 39.0% (83/213) | 55.9% (113/202) |
| Adrenaline | 76.0% | 24.0% (6/25) | 42.9% (12/28) | 60.0% (18/30) | 39.3% (11/28) | 59.4% (19/32) | 51.6% (16/31) | 35.0% (14/40) |
| Corrosive Wave | 13.0% | 53.8% (7/13) | 52.4% (11/21) | 64.3% (18/28) | 47.4% (9/19) | 61.3% (19/31) | 37.0% (10/27) | 66.7% (22/33) |
| Envenom | 28.1% | 36.4% (8/22) | 36.8% (7/19) | 29.6% (8/27) | 42.9% (12/28) | 48.5% (16/33) | 9.7% (3/31) | 43.8% (14/32) |
| Grand Finale | 3.7% | 11.8% (2/17) | 0.0% (0/26) | 35.7% (10/28) | 26.7% (8/30) | 17.9% (7/39) | 24.2% (8/33) | 8.3% (3/36) |
| Master Planner | 15.2% | 29.4% (5/17) | 35.0% (7/20) | 31.0% (9/29) | 26.9% (7/26) | 19.2% (5/26) | 13.0% (3/23) | 29.2% (7/24) |
| Prepared | 37.7% | 34.8% (179/514) | 55.9% (308/551) | 63.2% (371/587) | 60.2% (358/595) | 62.8% (385/613) | 52.6% (323/614) | 61.4% (378/616) |
| Silent skip | — | 24.0% (1337/5576) | 5.9% (361/6085) | 5.1% (337/6603) | 7.4% (474/6411) | 4.7% (313/6601) | 4.6% (303/6543) | 4.9% (324/6657) |

## Reproduction

Run these commands from `spirejoy/` in the prepared research workspace. This repository contains code and aggregates. Rerunning training also requires local simulator builds, content tables, self-play archives and self-trained parent checkpoints. The Apple Silicon research bundle contains exported actors and an offline runner with usage in START.md. No deployed game assistant is changed.

~~~sh
mkdir -p runs/g106
uv run --locked python g106_bank.py train 6
uv run --locked python g106_bank.py valid 6
uv run --locked python g106_rooms.py 3
for arm in local full
do
  uv run --locked --with torch python g106_train.py "$arm" 4
done
uv run --locked python g106_eval.py 4 binary practice control control_net cold_control_net stock
uv run --locked python g106_eval.py 4 local local_net cold_local_net extra full full_net cold_full_net off boost saving
uv run --locked --with torch python g106_proof.py
uv run --locked --with torch python g106_fidelity.py
uv run --locked --with torch python g106_audit.py 2
uv run --locked python g106_transfer.py 2
for arm in control local full
do
  uv run --locked python g106_receipts.py "$arm" 3
done
uv run --locked --with torch python g106_report.py
uv run --locked python g106_release.py
~~~
