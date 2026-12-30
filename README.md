# SpireJoy · Scratch 93

A from-scratch Transformer for deck building and combat. Ironclad and Silent share a token encoder and the first attention block. A directed knowledge graph adjusts card rankings within the take probability. An independent rule model scores the battle log at the end of each run.

[Full study](spirejoy/GRAPH93.md) · [Architecture and losses](spirejoy/GRAPH93.md#1-模型训练数据和损失) · [Evaluation](spirejoy/results/graph93.json) · [Draft audit](spirejoy/results/graph93-choices.json)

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

 TRAINING     Paired self-play → joint PPO and legal-action ranking
              Draft forks → auxiliary ranking of act and fight survival
              Won fights → KL over legal actions + KL among card plays
              KL updates token encoder + block 1 + combat block and head
              Independent terminal JoyRM reads completed battle logs
~~~

## Two-stage training

Start from a random initialization. For 64 batches, suppress the win term in both the paired runs and the alternatives. Use $J/2$ as the terminal return. For the next 64 batches, use $(W+J)/2$. The graph and simulator can supply domain knowledge. The learner uses its own checkpoints and self-play data. No author policy or human actions are used for training.

[JoyRM](spirejoy/joyrm/settled30.py) averages the following capped components over fights. Losing trajectories retain J.

| Evidence | Weight |
| --- | --- |
| Peak effective output in a turn | 35% |
| Resource links realized over adjacent turns | 30% |
| Useful extra draws | 20% |
| Supported reuse | 15% |

The joint objective includes clipped PPO and ranking losses at selected forks. At each selected draft, all legal actions including skip get four continuations. The [survival auxiliary](spirejoy/g93_survival.py) excludes the factual stream. A pair contributes if at least two new streams agree with the sign of the positive mean survival difference. It adds a pairwise logistic loss with weight 0.10, based on passing the act and clearing up to three fights. The score uses neither HP nor deck size. There are no rewards for card identity, graph agreement or skipping.

Training also distills the model’s own search-assisted decisions in successful fights into the shared encoder and combat tower. Each fine-tuning batch has 48 such updates. The teacher is detached. The loss includes KL over all legal actions and a second KL conditional on choosing to play a card.

## Paired evaluation

Final checkpoints on identical A10 starts from floor one. A proxy joy win requires a full win with $J\ge 0.70$. A dash means the denominator is zero. Scores have no human calibration. The win-only reference shares the random initialization and evaluation conditions. It also differs in auxiliary training. The matched control omits only the draft survival auxiliary.

| Model | Hero | Act 1 clears | Act 2 clears | Win rate | Joy wins / starts | Joy wins / wins | Mean J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Win only | Ironclad | 50 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1829 |
| Win only | Silent | 38 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2076 |
| Joy pretraining | Ironclad | 84 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1999 |
| Joy pretraining | Silent | 47 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2384 |
| Matched control | Ironclad | 129 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2241 |
| Matched control | Silent | 52 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2724 |
| Full | Ironclad | 120 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2104 |
| Full | Silent | 61 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2466 |
| Full without graph at inference | Ironclad | 109 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2061 |
| Full without graph at inference | Silent | 58 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2433 |
| Full without combat search | Ironclad | 5 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1679 |
| Full without combat search | Silent | 4 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1979 |

The matched control remains the research reference because the survival auxiliary lowered mean J for both heroes. Full and the matched control both cleared Act 1 on 181 of 2,000 starts. Neither policy cleared the run. The graph changed the top action in 2,375 of 7,248 Ironclad menus and 1,903 of 6,374 Silent menus. When evaluated without graph bias, the policy trained with the graph in stage two showed no clear final advantage in graph-aligned rankings. These are research checkpoints. The live advisor remains unchanged.

## Reward-menu pick rates

Each entry is conditional on the card being offered. Community counts are descriptive. Versions, progress and player populations may differ.

| Card | Community | Win only | Full | Graph off |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 36.4% (64/176) | 45.5% (96/211) | 33.2% (69/208) |
| Juggling | 11.1% | 24.1% (45/187) | 8.8% (18/205) | 5.1% (11/214) |
| Stoke | 49.7% | 20.0% (3/15) | 19.4% (7/36) | 10.7% (3/28) |
| Thrash | 39.7% | 25.0% (5/20) | 22.2% (8/36) | 43.8% (14/32) |
| Ironclad skip | — | 23.8% (1459/6125) | 12.3% (891/7248) | 12.3% (877/7121) |
| Acrobatics | 45.0% | 33.3% (57/171) | 37.2% (73/196) | 22.7% (44/194) |
| Adrenaline | 76.0% | 42.9% (6/14) | 50.0% (9/18) | 40.7% (11/27) |
| Corrosive Wave | 13.0% | 41.7% (5/12) | 47.8% (11/23) | 29.2% (7/24) |
| Envenom | 28.1% | 41.2% (7/17) | 50.0% (10/20) | 21.7% (5/23) |
| Grand Finale | 3.7% | 30.8% (4/13) | 11.5% (3/26) | 34.5% (10/29) |
| Master Planner | 15.2% | 25.0% (5/20) | 28.0% (7/25) | 18.5% (5/27) |
| Prepared | 37.7% | 35.6% (181/509) | 52.5% (276/526) | 43.0% (225/523) |
| Silent skip | — | 24.1% (1377/5711) | 11.1% (708/6374) | 11.4% (731/6388) |

## Reproduction

[Commands and dependencies](spirejoy/GRAPH93.md#reproduction). The public repository includes aggregate data and code. Exact training also uses the local self-play cache and simulation build. The offline inference bundle targets macOS on Apple Silicon and does not connect to a running game.
