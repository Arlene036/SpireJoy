# SpireJoy · Scratch 97

A from-scratch Transformer for deck building and combat. Ironclad and Silent share a token encoder and the first attention block. A directed knowledge graph adjusts card rankings within the take probability. An independent rule model scores the battle log at the end of each run.

[Full study](spirejoy/GRAPH97.md) · [Architecture and losses](spirejoy/GRAPH97.md#1-模型训练数据和损失) · [Evaluation](spirejoy/results/graph97.json) · [Draft audit](spirejoy/results/graph97-choices.json)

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


Combat search simulates three hidden worlds and four turn continuations per legal action, with up to four turns of lookahead. The policy distills its own search distribution in won fights with 48 transfer steps per batch.

## Navigation supervision

A frozen copy of the build policy controls map and camp choices. Each training menu includes every legal option and three paired continuations per option. There are 2,304 training menus and 512 held-out menus. All 16,212 training continuations ended in losses, so the win term gave no ranking information here.

The navigation loss ranks actions by their mean simulated return. For each unordered pair, the higher-return action gets a logistic ranking loss weighted by the absolute return difference capped at 0.35. Ties contribute zero. Terminal uses the sum of win and JoyRM scores. Bridge adds 0.35 times the current act completion flag. This auxiliary term affects only the navigation copy.

More and Full share the same step-128 scratch weights and 24 additional joint training batches. More freezes the original navigation policy. Full freezes Bridge. Both exclude these decisions from PPO. Training Bridge requires the additional offline simulation budget above.

## Evaluation

The A10 evaluation uses 1,000 matched floor-one starts per character and configuration, with a single training initialization. A proxy joy win requires victory and a terminal JoyRM score of at least 0.70. No run won. The fraction of wins meeting the threshold is undefined. JoyRM scores are uncalibrated proxies and include losses.

| Policy | Hero | Act 1 clear | Act 2 clear | Win | Proxy joy win / run | Mean J |
| --- | --- | --- | --- | --- | --- | --- |
| Win only | Ironclad | 7.3% | 0.2% | 0.0% | 0.0% | 0.1785 |
| Win only | Silent | 2.6% | 0.0% | 0.0% | 0.0% | 0.2075 |
| Joy pretraining | Ironclad | 9.0% | 0.2% | 0.0% | 0.0% | 0.1974 |
| Joy pretraining | Silent | 4.4% | 0.0% | 0.0% | 0.0% | 0.2338 |
| Practice | Ironclad | 13.2% | 0.2% | 0.0% | 0.0% | 0.2214 |
| Practice | Silent | 5.5% | 0.1% | 0.0% | 0.0% | 0.2671 |
| Terminal navigation | Ironclad | 17.6% | 0.9% | 0.0% | 0.0% | 0.2291 |
| Terminal navigation | Silent | 7.8% | 0.2% | 0.0% | 0.0% | 0.2794 |
| Bridge map only | Ironclad | 15.8% | 0.6% | 0.0% | 0.0% | 0.2273 |
| Bridge map only | Silent | 6.7% | 0.1% | 0.0% | 0.0% | 0.2763 |
| Bridge camp only | Ironclad | 13.8% | 0.2% | 0.0% | 0.0% | 0.2224 |
| Bridge camp only | Silent | 5.2% | 0.1% | 0.0% | 0.0% | 0.2678 |
| Bridge navigation | Ironclad | 16.6% | 1.0% | 0.0% | 0.0% | 0.2288 |
| Bridge navigation | Silent | 7.2% | 0.1% | 0.0% | 0.0% | 0.2777 |
| More | Ironclad | 14.4% | 0.4% | 0.0% | 0.0% | 0.2275 |
| More | Silent | 6.1% | 0.1% | 0.0% | 0.0% | 0.2667 |
| Full | Ironclad | 18.8% | 0.8% | 0.0% | 0.0% | 0.2335 |
| Full | Silent | 9.1% | 0.1% | 0.0% | 0.0% | 0.2813 |
| Full without graph | Ironclad | 18.3% | 0.9% | 0.0% | 0.0% | 0.2362 |
| Full without graph | Silent | 8.2% | 0.1% | 0.0% | 0.0% | 0.2773 |
| Full at 4× graph | Ironclad | 20.2% | 0.6% | 0.0% | 0.0% | 0.2331 |
| Full at 4× graph | Silent | 9.5% | 0.1% | 0.0% | 0.0% | 0.2799 |
| Full without combat search | Ironclad | 2.1% | 0.0% | 0.0% | 0.0% | 0.1842 |
| Full without combat search | Silent | 0.6% | 0.0% | 0.0% | 0.0% | 0.2298 |

Full improved Act 1 clearance over More by 4.4 percentage points for Ironclad and 3.0 for Silent. Paired 95% bootstrap intervals were [1.5, 7.3] and [0.9, 5.1]. Deaths in Act 1 elite encounters fell by 103 and 105 per thousand starts. Act 2 gains remain uncertain. The [camp analysis](spirejoy/results/graph97-camp.json) found weaker subsequent engine outcomes on Silent camp menus when the auxiliary term was enabled.

## Knowledge graph and context

On a fixed panel of 80 graph-sensitive menus per character, the graph changed Full's top card in 46.3% and 47.5% of cases, respectively. With external scores disabled, the network's agreement with the graph fell from 54.6% to 54.0% on Ironclad and from 57.3% to 52.5% on Silent. These comparisons measure sensitivity. They cannot establish whether following the graph helps win.

In [separate input interventions](spirejoy/results/graph97-context.json), replacing deck tokens with the graph disabled changed the leading card on 2/78 Ironclad and 6/78 Silent menus. Replacing relics alone gave the same counts. These synthetic interventions do not estimate causal value. One option field for duplicate counts was zero in all 57 cases where a matching deck ID was present. Recomputing the field offline changed the top action on 1/50 affected menus. The released models and evaluation retain the original inputs.

## Reward-menu pick rates

The [community panel](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent runs in Spire Codex v0.111.0. Version and progression differences limit comparability. Pick rates use offers as the denominator. The panel is held out of training.

| Card | Community | Win only | Full | Graph off |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 34.9% (66/189) | 51.9% (124/239) | 48.4% (105/217) |
| Juggling | 11.1% | 25.1% (45/179) | 21.7% (47/217) | 13.5% (30/223) |
| Stoke | 49.7% | 12.5% (2/16) | 18.4% (9/49) | 24.5% (12/49) |
| Thrash | 39.7% | 11.5% (3/26) | 31.2% (15/48) | 37.3% (19/51) |
| Ironclad skip | — | 25.1% (1554/6186) | 5.8% (455/7855) | 5.6% (443/7898) |
| Acrobatics | 45.0% | 36.0% (64/178) | 48.5% (99/204) | 37.7% (77/204) |
| Adrenaline | 76.0% | 22.2% (4/18) | 27.3% (6/22) | 57.1% (12/21) |
| Corrosive Wave | 13.0% | 35.7% (5/14) | 59.1% (13/22) | 33.3% (8/24) |
| Envenom | 28.1% | 38.9% (7/18) | 31.6% (12/38) | 18.5% (5/27) |
| Grand Finale | 3.7% | 27.3% (3/11) | 23.1% (6/26) | 44.8% (13/29) |
| Master Planner | 15.2% | 19.0% (4/21) | 22.9% (8/35) | 17.2% (5/29) |
| Prepared | 37.7% | 33.9% (162/478) | 58.5% (327/559) | 50.6% (274/541) |
| Silent skip | — | 24.4% (1338/5480) | 7.3% (481/6611) | 6.9% (448/6509) |

## Reproduction

[Commands and dependencies](spirejoy/GRAPH97.md#reproduction). This branch contains the code and aggregate results. Exact reproduction also requires the generated simulation environment, self-play banks and scratch checkpoints. This is a research model. The in-game advisor remains unchanged.
