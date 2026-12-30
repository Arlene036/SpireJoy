# SpireJoy · Scratch 96

A from-scratch Transformer for deck building and combat. Ironclad and Silent share a token encoder and the first attention block. A directed knowledge graph adjusts card rankings within the take probability. An independent rule model scores the battle log at the end of each run.

[Full study](spirejoy/GRAPH96.md) · [Architecture and losses](spirejoy/GRAPH96.md#1-模型训练数据和损失) · [Evaluation](spirejoy/results/graph96.json) · [Draft audit](spirejoy/results/graph96-choices.json)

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


The learner combines clipped PPO with legal-action ranking and auxiliary losses for combat, draft selection and the relative value of stopping. Each sampled draft fork tests all legal actions, including skip when available, with four continuations per action. The model can use HP and deck size as state. Neither feature yields a reward. Named cards, skipping and graph agreement receive no bonus.


Combat search simulates three hidden worlds and four turn continuations per legal action, with up to four turns of lookahead. The policy distills its own search distribution in won fights with 48 transfer steps per batch. The two new policies use the same 384 restored decision points, paired by search condition. Full prioritizes later positions. Mixed shuffles the order within each search stratum. The other five starts per hero and batch remain fixed. The evaluation covers one training seed.

## Paired evaluation

Final checkpoints on identical A10 starts from floor one. A proxy joy win requires a full win with $J\ge 0.70$. A dash means no wins. The scores have no human calibration. The win-only reference shares the random initialization and evaluation conditions but differs in auxiliary training. Practice uses the same optimizer as Mixed and Full with different restored decisions. Each condition has 1,000 starts per hero. The graph-off condition disables the graph at inference only.

| Model | Hero | Act 1 clears | Act 2 clears | Win rate | Joy wins / starts | Joy wins / wins | Mean J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Win only | Ironclad | 60 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1810 |
| Win only | Silent | 25 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2080 |
| Joy pretraining | Ironclad | 91 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2037 |
| Joy pretraining | Silent | 44 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2332 |
| Practice | Ironclad | 143 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2233 |
| Practice | Silent | 64 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2740 |
| Mixed | Ironclad | 121 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2200 |
| Mixed | Silent | 47 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2582 |
| Full | Ironclad | 113 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2182 |
| Full | Silent | 45 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2612 |
| Full without graph at inference | Ironclad | 104 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2150 |
| Full without graph at inference | Silent | 45 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2602 |
| Full at four times graph weight | Ironclad | 124 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2178 |
| Full at four times graph weight | Silent | 53 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2600 |
| Full without combat search | Ironclad | 6 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1747 |
| Full without combat search | Silent | 3 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2177 |

### What the experiment shows

Full and Mixed finished 64 joint batches after Joy-only pretraining. With the same 384 restored decision points, training later positions first showed no first-act advantage over a stratified shuffle. Full produced two victories across 10,280 training draft continuations. Removing the win term from the auxiliary card targets changed one of 640 target distributions and left its top choice unchanged. This check isolates the card-ranking loss. It does not measure the effect of the win term on PPO.

The [matched graph audit](spirejoy/results/graph96-alignment.json) checks the actual direction of the simulated returns at the restored reward menus. Both heroes' intervals for the return difference include zero. The [deployment-free policy checks](spirejoy/results/graph96-audit.json) compare rankings with graph assistance enabled and disabled. The [Act 2 swap experiment](spirejoy/results/graph96-handoff.json) keeps first-act histories fixed while changing which weights supply the build and combat actions.

This is a research checkpoint. It remains outside the game client.

With the graph enabled, Full changed the top card on 46/80 Ironclad and 44/80 Silent menus with nonzero score differences. With the graph disabled, Silent's pairwise agreement with the graph fell from 58.1% to 49.2% during fine-tuning. The paired change was −9.0 percentage points with a 95% bootstrap interval of [−15.4, −3.1]. This panel measures agreement, not play quality or intent. The Fixed Boss panel showed 253/512 wins with search and 78/512 without it. No condition produced a complete floor-one victory. The target share of joyful wins remains unmeasurable.

## Reward-menu pick rates

Each entry is conditional on the card being offered. The [community panel](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent standard solo A10 games on v0.111.0. Versions, progress and player populations may differ.

| Card | Community | Win only | Full | Graph off |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 34.1% (47/138) | 57.0% (102/179) | 42.9% (78/182) |
| Juggling | 11.1% | 21.4% (42/196) | 19.0% (41/216) | 10.3% (23/224) |
| Stoke | 49.7% | 25.0% (7/28) | 20.0% (6/30) | 41.7% (10/24) |
| Thrash | 39.7% | 20.8% (5/24) | 22.7% (5/22) | 34.5% (10/29) |
| Ironclad skip | — | 22.5% (1386/6153) | 7.3% (529/7266) | 7.3% (517/7131) |
| Acrobatics | 45.0% | 39.1% (59/151) | 51.9% (94/181) | 42.8% (74/173) |
| Adrenaline | 76.0% | 35.3% (6/17) | 38.1% (8/21) | 47.4% (9/19) |
| Corrosive Wave | 13.0% | 33.3% (8/24) | 40.0% (6/15) | 26.3% (5/19) |
| Envenom | 28.1% | 63.2% (12/19) | 68.4% (13/19) | 32.0% (8/25) |
| Grand Finale | 3.7% | 18.8% (3/16) | 14.3% (3/21) | 23.8% (5/21) |
| Master Planner | 15.2% | 0.0% (0/20) | 17.4% (4/23) | 23.1% (6/26) |
| Prepared | 37.7% | 31.8% (153/481) | 51.3% (260/507) | 43.6% (220/505) |
| Silent skip | — | 23.7% (1329/5611) | 10.3% (614/5951) | 9.8% (579/5914) |

## Reproduction

[Commands and dependencies](spirejoy/GRAPH96.md#reproduction). The public repository includes aggregate data and code. Exact training also uses the local self-play cache and simulation build. The offline inference bundle targets macOS on Apple Silicon and does not connect to a running game.
