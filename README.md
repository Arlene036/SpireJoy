# SpireJoy · Scratch 92

An offline two-stage Transformer policy for Ironclad and Silent. It combines a build tower, a combat tower and a directed knowledge graph. A separate rule model scores realized combat effects after each run. No live advisor was updated.

[Experiment plan](spirejoy/GRAPH92_PLAN.md) · [Technical report](spirejoy/GRAPH92.md) · [Results](spirejoy/results/graph92.json) · [Fixed encounters](spirejoy/results/graph92-exam.json) · [Graph and action audits](spirejoy/results/graph92-audit.json)

## Architecture

~~~text
One bracket = one token. Build and Combat are separate decision snapshots.

 BUILD   [State] [Boss] [Map node] [Deck card + count] [Deck card+] [Relic]
         [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT  [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
         [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE  [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 State includes hero, act and contextual resources.
 Card tokens carry entity ID, location and available state such as upgrades.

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
        Take mass, skip    Rank cards        Add search offset
              │            + graph bias            │
              │            softmax(T=.35)        softmax
              ╰──────────────┘                     │
            [P(A)] [P(B+)] [P(C)] [P(skip)]     [P(X)] [P(Y)] ...

 EACH BLOCK   U = RMSNorm(X)           Q = UWq    K = UWk    V = UWv
              Y = X + SelfAttention(Q,K,V)         two heads of width 16
              H = Y + SwiGLU(RMSNorm(Y))           32 → 80 → 32
 EACH HEAD    one logit per action, using the option, state and action kind
              score = wᵀ SiLU(Wo h_option + Ws h_state + Wk e_kind + b) + c

 TRAINING     Joint PPO and fork ranking update both towers
              Won fights → KL over legal actions + KL among card plays
              KL updates token encoder + block 1 + combat block and head
              Independent terminal JoyRM reads completed battle logs
~~~

One 209,810-parameter network serves both heroes. The first Transformer block is shared. The second block and action heads specialize by task. Each block computes self-attention over the current state and the legal options. The directed graph modifies relative card scores while preserving total skip probability at a given offer. Unmapped edges have no effect. The graph targets v0.115.0 and the simulator uses v0.111.0.

## Training

1. Start from a verified random initialization. Pretrain on $J/2$ for 64 batches. Retain both weights and optimizer state.
2. Train on $(W+J)/2$ for 64 batches. $W$ is one for a completed climb. Use paired PPO and same-state comparisons, with card ranking, battle outcome and relative skip ordering losses. Evaluate all legal actions at selected forks. Every batch includes fresh runs and training-only resets, with two third-act resets per hero.
3. Within each fine-tuning batch, distill successful search-assisted combat decisions into the shared encoder and combat tower for 48 updates. Use full-action KL plus the teacher probability of playing a card times the conditional KL among playable alternatives. The teacher distribution is detached.

[JoyRM](spirejoy/joyrm/settled30.py) averages capped scores for peak effective output (35%), realized resource links (30%), useful draw (20%) and supported reuse (15%) across combats. Losing runs retain J. No author policy weights or player decisions enter training. No rewards for particular cards, deck size, skipping, graph compliance or remaining HP. Search, the simulator, self-play resets and the graph contribute domain knowledge.

## Paired evaluation

Each arm starts at floor one on the same 1,000 A10 openings per hero. A proxy joy win requires a full win and $J\ge 0.70$. A dash means the denominator is zero. J measures battle events. It has no human calibration.

| Policy | Hero | Act 1 clear | Act 2 clear | Full wins | Proxy joy / wins | Mean J |
| --- | --- | --- | --- | --- | --- | --- |
| Win only | Ironclad | 4.5% (45/1000) | 0.2% (2/1000) | 0.0% (0/1000) | — | 0.1848 |
| Win only | Silent | 2.7% (27/1000) | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2062 |
| Joy only | Ironclad | 9.4% (94/1000) | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2055 |
| Joy only | Silent | 5.0% (50/1000) | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2344 |
| Full | Ironclad | 13.6% (136/1000) | 0.2% (2/1000) | 0.0% (0/1000) | — | 0.2257 |
| Full | Silent | 6.1% (61/1000) | 0.1% (1/1000) | 0.0% (0/1000) | — | 0.2754 |
| Graph off | Ironclad | 11.6% (116/1000) | 0.1% (1/1000) | 0.0% (0/1000) | — | 0.2195 |
| Graph off | Silent | 5.1% (51/1000) | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2745 |
| Graph ×4 | Ironclad | 13.9% (139/1000) | 0.4% (4/1000) | 0.0% (0/1000) | — | 0.2242 |
| Graph ×4 | Silent | 7.3% (73/1000) | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2705 |
| No battle search | Ironclad | 0.7% (7/1000) | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1730 |
| No battle search | Silent | 0.0% (0/1000) | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2164 |

Full cleared Act 1 in 13.6% of Ironclad starts and 6.1% of Silent starts. Only three of the 2,000 runs cleared Act 2. No Full run won the climb. The share of proxy joy wins among wins is undefined. The model remains experimental.

On 512 fixed boss entrances, the network alone won 91 fights. Search restricted to card and target ranking won 192. Search restricted to the overall probability of playing a card and other actions won 136. Full search won 249. Search with combat network scores zeroed won 248. These encounters measure combat on prebuilt decks.

Disabling the graph on identical Full offers changed the top action on 2,406 of 7,306 Ironclad menus and 1,497 of 6,248 Silent menus. This shows inference sensitivity. Testing whether the network retains graph information requires a matched training control.

## Reward-menu pick rates

[Model choices](spirejoy/results/graph92-choices.json) use picks divided by offers. [Community aggregates](spirejoy/results/graph15.json) are descriptive. Versions and offer mixes differ. Rare cards have few observations.

| Card | Community | Win only | Full | Graph off |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 36.5% (66/181) | 64.5% (136/211) | 52.4% (110/210) |
| Juggling | 11.1% | 22.2% (42/189) | 9.7% (22/227) | 11.1% (24/216) |
| Stoke | 49.7% | 14.8% (4/27) | 33.3% (12/36) | 36.8% (14/38) |
| Thrash | 39.7% | 11.1% (2/18) | 16.2% (6/37) | 52.8% (19/36) |
| Ironclad skip | — | 24.5% (1482/6061) | 8.7% (637/7306) | 8.8% (619/7058) |
| Acrobatics | 45.0% | 34.8% (54/155) | 52.4% (97/185) | 41.3% (78/189) |
| Adrenaline | 76.0% | 18.8% (3/16) | 50.0% (12/24) | 68.2% (15/22) |
| Corrosive Wave | 13.0% | 27.3% (3/11) | 75.0% (9/12) | 38.9% (7/18) |
| Envenom | 28.1% | 53.3% (8/15) | 34.8% (8/23) | 10.5% (2/19) |
| Grand Finale | 3.7% | 12.5% (2/16) | 20.0% (6/30) | 37.0% (10/27) |
| Master Planner | 15.2% | 13.3% (2/15) | 11.8% (2/17) | 4.8% (1/21) |
| Prepared | 37.7% | 31.9% (160/501) | 54.3% (300/552) | 49.1% (278/566) |
| Silent skip | — | 24.6% (1354/5500) | 7.4% (461/6248) | 7.5% (462/6123) |

## Reproduction

[Commands, checkpoints and limitations](spirejoy/GRAPH92.md#reproduction). The standalone evaluation package targets macOS on Apple Silicon. The public repository contains code and aggregate results. Rebuilding the training runs also requires local self-play records and the simulator build.
