# SpireJoy · Scratch 94

A from-scratch Transformer for deck building and combat. Ironclad and Silent share a token encoder and the first attention block. A directed knowledge graph adjusts card rankings within the take probability. An independent rule model scores the battle log at the end of each run.

[Full study](spirejoy/GRAPH94.md) · [Architecture and losses](spirejoy/GRAPH94.md#1-模型训练数据和损失) · [Evaluation](spirejoy/results/graph94.json) · [Draft audit](spirejoy/results/graph94-choices.json)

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
        Take mass, skip    Rank cards        Search offset (4 or 10)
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
              Draft forks → card ranking and relative value of stopping
              Assisted fights → all-action KL + conditional play KL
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


The learner combines clipped PPO with legal-action ranking and auxiliary losses for combat, draft selection and the relative value of stopping. Each sampled draft fork includes every legal action, including skip, with four continuations per action. The model can use HP and deck size as state. Neither feature yields a reward. Named cards, skipping and graph agreement receive no bonus.

At each assisted combat decision, the search samples three possible hidden worlds. It tries ten within-turn continuations per action in each world, keeps the best and looks up to four turns ahead with a discount of 0.65. Full distills its own detached search distribution from both won and lost fights into the shared encoder and combat tower. There are 48 distillation updates per fine-tuning batch. The two terms are KL over all options and KL over legal card plays weighted by their total teacher probability.

## Paired evaluation

Final checkpoints on identical A10 starts from floor one. A proxy joy win requires a full win with $J\ge 0.70$. A dash means the denominator is zero. Scores have no human calibration. The win-only reference shares the random initialization and evaluation conditions. It also differs in auxiliary training. Wide restricts distillation to won fights. Practice uses the same filter and trains with four within-turn trials. The main evaluation uses ten trials for each model.

| Model | Hero | Act 1 clears | Act 2 clears | Win rate | Joy wins / starts | Joy wins / wins | Mean J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Win only | Ironclad | 71 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1869 |
| Win only | Silent | 27 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2135 |
| Joy pretraining | Ironclad | 109 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2126 |
| Joy pretraining | Silent | 45 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2433 |
| Practice | Ironclad | 160 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2342 |
| Practice | Silent | 54 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2800 |
| Wide | Ironclad | 124 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2242 |
| Wide | Silent | 42 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2766 |
| Full | Ironclad | 134 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2289 |
| Full | Silent | 64 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2810 |
| Full without graph at inference | Ironclad | 130 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2255 |
| Full without graph at inference | Silent | 51 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2777 |
| Full without combat search | Ironclad | 7 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1724 |
| Full without combat search | Silent | 1 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2240 |

### What the tests show

- **The network still relies on search.** On 512 identical Boss entrances, Full won 95 fights unaided, 245 with four trials and 250 with ten. The ten-trial gain over four was 0.98 percentage points with a paired 95% interval of −1.95 to +3.91.
- **The terminal win signal is sparse.** Only 8 of 640 Full draft forks had different win rates across actions. Full won two paired training trajectories, both from restored states of a single opening. It did not win from floor one in the main evaluation.
- **A graph can change a choice immediately.** On Full's own menus the graph changed the top action in 2,608/7,310 Ironclad and 1,651/6,287 Silent decisions. This measures the external adjustment. It cannot establish that the network has learned to use the suggested components in combat.
- **This is a research checkpoint.** The first-act changes relative to Practice were −2.6 points for Ironclad and +1.0 for Silent. Both paired intervals include zero. The live advisor is unchanged.

On five natural Full runs with Master Planner, the log recorded 34 draws and one play. Trying the first legal play in 19 fights lowered estimated fight success by 14.1 percentage points against taking another action first. These 447 continuations share only five starts. The result depends on the decks and the continuation policy. [Replay evidence](spirejoy/GRAPH94.md#谋划专家的五次自然抓取)

## Reward-menu pick rates

Each entry is conditional on the card being offered. The [community panel](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent standard solo A10 games on v0.111.0. Versions, progress and player populations may differ.

| Card | Community | Win only | Full | Graph off |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 35.7% (80/224) | 53.3% (129/242) | 43.8% (110/251) |
| Juggling | 11.1% | 19.0% (33/174) | 22.5% (50/222) | 14.3% (31/217) |
| Stoke | 49.7% | 20.0% (6/30) | 22.5% (9/40) | 27.3% (9/33) |
| Thrash | 39.7% | 15.4% (4/26) | 18.2% (6/33) | 30.2% (13/43) |
| Ironclad skip | — | 24.9% (1590/6398) | 6.0% (438/7310) | 6.1% (452/7369) |
| Acrobatics | 45.0% | 34.2% (66/193) | 54.8% (119/217) | 49.1% (106/216) |
| Adrenaline | 76.0% | 28.0% (7/25) | 39.1% (9/23) | 65.2% (15/23) |
| Corrosive Wave | 13.0% | 64.7% (11/17) | 50.0% (10/20) | 29.4% (5/17) |
| Envenom | 28.1% | 29.4% (5/17) | 42.1% (8/19) | 33.3% (6/18) |
| Grand Finale | 3.7% | 21.4% (3/14) | 16.7% (4/24) | 40.0% (6/15) |
| Master Planner | 15.2% | 21.1% (4/19) | 26.3% (5/19) | 15.0% (3/20) |
| Prepared | 37.7% | 33.2% (185/558) | 60.8% (356/586) | 55.9% (321/574) |
| Silent skip | — | 23.7% (1357/5726) | 5.3% (336/6287) | 5.1% (314/6129) |

## Reproduction

[Commands and dependencies](spirejoy/GRAPH94.md#reproduction). The public repository includes aggregate data and code. Exact training also uses the local self-play cache and simulation build. The offline inference bundle targets macOS on Apple Silicon and does not connect to a running game.
