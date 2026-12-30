# SpireJoy · Scratch 95

A from-scratch Transformer for deck building and combat. Ironclad and Silent share a token encoder and the first attention block. A directed knowledge graph adjusts card rankings within the take probability. An independent rule model scores the battle log at the end of each run.

[Full study](spirejoy/GRAPH95.md) · [Architecture and losses](spirejoy/GRAPH95.md#1-模型训练数据和损失) · [Evaluation](spirejoy/results/graph95.json) · [Draft audit](spirejoy/results/graph95-choices.json)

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

 TRAINING     Paired self-play → joint PPO and legal-action ranking
              Draft forks → card ranking and relative value of stopping
              Assisted fights → all-action KL + conditional play KL
              Repeated combat forks → pair loss on streams 1–3
              Stream 4 → held diagnostic, never a training target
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


At each assisted combat decision, the search simulates three hidden worlds with four turn continuations per legal action, then looks ahead up to four turns. The frozen teaching target adds the search correction to half the network logits. All fights contribute. Failed elites and Act 2 losses have a second entry in the pool. There are 48 transfer steps per batch. Every fourth step also trains on relative fight outcomes from three replay streams. A fourth stream is reserved for diagnostics.

## Paired evaluation

Final checkpoints on identical A10 starts from floor one. A proxy joy win requires a full win with $J\ge 0.70$. A dash means no wins. The scores have no human calibration. The win-only reference shares the random initialization and evaluation conditions but differs in auxiliary training. Practice distills only successful battles using the original search policy. Equal and Full share the modified training setup. Full weights the combat loss by agreement across simulations. Equal gives each eligible menu equal weight.

| Model | Hero | Act 1 clears | Act 2 clears | Win rate | Joy wins / starts | Joy wins / wins | Mean J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Win only | Ironclad | 54 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1830 |
| Win only | Silent | 27 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2117 |
| Joy pretraining | Ironclad | 111 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1982 |
| Joy pretraining | Silent | 36 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2347 |
| Practice | Ironclad | 159 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2256 |
| Practice | Silent | 52 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2701 |
| Equal | Ironclad | 110 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2057 |
| Equal | Silent | 56 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2631 |
| Full | Ironclad | 124 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2163 |
| Full | Silent | 69 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2744 |
| Full without graph at inference | Ironclad | 138 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2157 |
| Full without graph at inference | Silent | 49 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2695 |
| Full without combat search | Ironclad | 2 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1601 |
| Full without combat search | Silent | 4 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2085 |

**Research checkpoint.** Full improved mean J over Equal by 0.0105 on Ironclad and 0.0114 on Silent. The paired Act 1 differences were +1.4 and +1.3 percentage points. Both intervals included zero. Against Practice, Full cleared Act 1 less often on Ironclad (−3.5 points, 95% paired interval −6.3 to −0.8). No primary model won a complete run. The 70% objective remains unverified.

Only one of Full's 2,048 paired fine-tuning trajectories won, from a restored late Ironclad position. Removing the win term from the recorded forks changed the card target on five of 320 Ironclad menus and zero of 320 Silent menus. Among 39 matched context pairs per hero, moving the same options to a different state with graph assistance disabled changed Full's preferred card in 8 of 78 Ironclad and 5 of 78 Silent decisions. Transfer of specific graph relationships remains unproven.

Full took Master Planner in six Silent runs but never played it. Four of 6,925 Silent fights showed an observed discard refund from a positive energy balance funding another draw. In one of those fights a newly drawn instance was played for a directly attributed result in the same turn. No card name enters the objective. The [matched-context test](spirejoy/results/graph95-context.json) and [post-run forks](spirejoy/results/graph95-followup.json) are diagnostics only.

## Reward-menu pick rates

Each entry is conditional on the card being offered. The [community panel](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent standard solo A10 games on v0.111.0. Versions, progress and player populations may differ.

| Card | Community | Win only | Full | Graph off |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 40.5% (75/185) | 53.6% (111/207) | 43.6% (92/211) |
| Juggling | 11.1% | 20.6% (40/194) | 14.6% (35/239) | 12.4% (30/241) |
| Stoke | 49.7% | 40.9% (9/22) | 21.3% (10/47) | 29.7% (11/37) |
| Thrash | 39.7% | 5.6% (1/18) | 10.0% (4/40) | 26.5% (9/34) |
| Ironclad skip | — | 24.6% (1520/6178) | 9.6% (692/7223) | 9.9% (721/7290) |
| Acrobatics | 45.0% | 37.8% (68/180) | 48.3% (101/209) | 36.8% (74/201) |
| Adrenaline | 76.0% | 33.3% (5/15) | 44.0% (11/25) | 43.8% (7/16) |
| Corrosive Wave | 13.0% | 37.5% (6/16) | 45.5% (10/22) | 43.5% (10/23) |
| Envenom | 28.1% | 50.0% (10/20) | 44.0% (11/25) | 0.0% (0/18) |
| Grand Finale | 3.7% | 23.5% (4/17) | 33.3% (9/27) | 42.9% (9/21) |
| Master Planner | 15.2% | 16.7% (2/12) | 28.6% (6/21) | 23.8% (5/21) |
| Prepared | 37.7% | 32.5% (163/501) | 58.0% (318/548) | 55.1% (298/541) |
| Silent skip | — | 22.7% (1272/5613) | 7.8% (494/6329) | 7.3% (451/6161) |

## Reproduction

[Commands and dependencies](spirejoy/GRAPH95.md#reproduction). The public repository includes aggregate data and code. Exact training also uses the local self-play cache and simulation build. The offline inference bundle targets macOS on Apple Silicon and does not connect to a running game.
