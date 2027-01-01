# SpireJoy · Scratch 125

An offline research policy for Ironclad and Silent at A10. One Transformer encodes the visible game state. The Build and Combat towers have separate second layers and action heads. A directed knowledge graph changes the ranking of offered cards. A separate deterministic reward model scores combat effects after the run.

**The joint policy won 0 of 1,000 fresh starts per hero.** Its average rule score rose by 0.0040 for Ironclad and 0.0056 for Silent against the matched survival arm. Neither hero showed a clear improvement in act completion. The fraction of enjoyable wins among victories is undefined.

On 121 held Act 2 draft menus, removing the graph changed 63 top choices. Keeping the graph enabled and comparing the joint policy with its parent changed none. This candidate is for offline analysis only.


[Evaluation report](spirejoy/GRAPH125.md) · [Training protocol](spirejoy/GRAPH125_PLAN.md) · [Model and loss](spirejoy/g125_train.py) · [Rule model](spirejoy/joyrm/sequence125.py) · [Paired results](spirejoy/results/graph125.json) · [Battle evidence](spirejoy/results/graph125-events.json) · [Graph checks](spirejoy/results/graph125-held.json)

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
              │            softmax(T=.35)       softmax(T=.30)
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

 FIT         Six sampled runs per hero and opening
             [Run 1] [Run 2] [Run 3] [Run 4] [Run 5] [Run 6]
                        Terminal reward model
                 S = survival   T = sustained effects
                  │                    │
           All six runs        Same progress peers only
                  │                    │
              PPO(S)           PPO((S + T) / sqrt(2))
              survival         joint    (advantages standardized)
                  │                    │
              Both train on every legal draft action, including Skip,
              using three independent continuation streams per action.
              Shared block and both private towers receive gradients.
              Frozen embeddings, navigation, graph and rule model.
~~~

The graph uses existing cards and directed prerequisites. It preserves the probability of taking any card versus skipping and reranks the individual cards. Missing relationships add no score. The simulator uses v0.111.0 and the graph targets v0.115.0. A finite combat search adds an action offset before temperature scaling. The training code replays the recorded offset and graph scores when recomputing policy probabilities.

## Training

All policies descend from the same [random initialization](spirejoy/results/graph103-origin.json). No upstream trained policy weights or human actions enter training. The early controls use 128 batches. The binary control rewards complete wins alone. The two-stage practice control uses half the rule score for 64 batches and the mean of the rule score and binary win for another 64. These recipes differ in effective update counts, sampling and auxiliary training. They cannot isolate the timing of the win term.

Both continuation arms start from the same self-trained parent. Each uses the same 1,536 complete rollouts across both heroes, six per opening, plus 144 paired draft menus. Every legal option in these menus has three continuation trials. Neither arm gives a direct reward for a card identity, graph agreement, deck size, skipping or remaining health.

The survival return S combines a full win, confirmed act transitions and up to four cleared fights per act. The sustained score T sums the best contiguous window of up to four fights per act and divides by twelve. Lost fights contribute zero to T. The score of a fight combines capped output, linked effects, productive draws and reuse with weights 0.35, 0.30, 0.20 and 0.15.

S is centered against the other five runs. T is centered against peers at identical progress in the same opening. A run with no such peer gets zero T advantage. The advantages are separately scaled to unit RMS per hero. The survival arm uses the first advantage. Joint uses their sum divided by the square root of two.

$$
L=0.50L_{combat}+0.25L_{draft}+0.15L_{other}+0.10D_{KL}(q_{fork}\Vert\pi)
$$

Each policy term uses clipped PPO with a 0.20 clip range and a 0.05 penalty on forward KL from the collection policy. The fork target uses observed survival after each legal draft option. Both arms update the shared block, both private blocks and the two heads for 128 Adam steps. Embeddings, navigation, graph and scoring rules stay fixed. [Training data and checksums](spirejoy/results/graph125-training.json) · [Replay checks](spirejoy/results/graph125-audit.json)

## Paired A10 outcomes

Each policy played the same 1,000 fresh openings per hero from floor one. Act columns count clears. Boss columns count arrivals. J averages all observed fights. A joy win requires a full win and J of at least 0.70. This is an uncalibrated proxy. A dash indicates no denominator.

| Hero | Policy | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | J | T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 99 | 10 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1894 | 0.0769 |
| Ironclad | practice | 166 | 28 | 8 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2315 | 0.1067 |
| Ironclad | parent | 227 | 48 | 11 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2416 | 0.1181 |
| Ironclad | survival | 224 | 42 | 4 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2406 | 0.1151 |
| Ironclad | joint | 234 | 50 | 7 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2446 | 0.1195 |
| Silent | binary | 45 | 3 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2182 | 0.0803 |
| Silent | practice | 61 | 3 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2779 | 0.1058 |
| Silent | parent | 139 | 18 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2830 | 0.1208 |
| Silent | survival | 145 | 18 | 5 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2859 | 0.1225 |
| Silent | joint | 158 | 12 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2915 | 0.1265 |

## Draft behavior

Each cell shows selections over reward menus offering the card. Skip uses all reward menus. The community comparison uses [Spire Codex standard solo A10 runs](spirejoy/V8_FORK_RESULTS.md) for v0.111.0. It is evaluation only. The set of offers changes with route and survival. [Counts and conditioned picks](spirejoy/results/graph125-choices.json) · [Later card use](spirejoy/results/graph125-usage.json)

| Reward menu | Community | binary | practice | parent | survival | joint |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 38.6% (81/210) | 53.7% (122/227) | 49.6% (112/226) | 47.6% (109/229) | 47.9% (112/234) |
| Ironclad · Juggling | 11.1% (1571/14151) | 26.2% (56/214) | 16.0% (40/250) | 19.6% (55/280) | 16.7% (47/281) | 18.9% (54/285) |
| Ironclad · Stoke | 49.7% (2782/5602) | 29.2% (14/48) | 27.7% (13/47) | 26.2% (17/65) | 19.4% (14/72) | 23.3% (17/73) |
| Ironclad · Thrash | 39.7% (2213/5572) | 19.0% (4/21) | 25.6% (10/39) | 30.4% (14/46) | 27.5% (14/51) | 31.0% (18/58) |
| Ironclad · Skip | — | 24.1% (1588/6584) | 8.1% (629/7743) | 5.9% (484/8186) | 6.3% (515/8220) | 6.2% (517/8314) |
| Silent · Acrobatics | 45.0% (4977/11060) | 42.6% (75/176) | 59.1% (114/193) | 39.7% (81/204) | 39.2% (83/212) | 45.5% (95/209) |
| Silent · Adrenaline | 76.0% (3707/4877) | 64.3% (9/14) | 61.1% (11/18) | 58.6% (17/29) | 52.0% (13/25) | 50.0% (15/30) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 36.4% (8/22) | 43.3% (13/30) | 60.0% (21/35) | 65.6% (21/32) | 51.4% (18/35) |
| Silent · Envenom | 28.1% (1372/4886) | 57.9% (11/19) | 32.1% (9/28) | 40.0% (16/40) | 52.5% (21/40) | 37.0% (17/46) |
| Silent · Grand Finale | 3.7% (183/4907) | 28.0% (7/25) | 31.2% (10/32) | 37.2% (16/43) | 32.6% (14/43) | 32.6% (14/43) |
| Silent · Master Planner | 15.2% (736/4847) | 27.6% (8/29) | 31.4% (11/35) | 15.9% (7/44) | 20.0% (9/45) | 20.8% (11/53) |
| Silent · Prepared | 37.7% (12205/32390) | 34.6% (189/547) | 55.3% (324/586) | 48.2% (311/645) | 48.0% (317/661) | 49.4% (330/668) |
| Silent · Skip | — | 23.4% (1375/5875) | 6.4% (406/6337) | 8.9% (643/7211) | 8.5% (626/7341) | 8.1% (598/7347) |

## Reproduction

The commands run under `spirejoy/` with the matching local roll122 and roll122salt simulators, graph, self-trained checkpoints and paired menu bank. This repository publishes source and aggregate evidence. Raw trajectories and the Apple Silicon evaluation bundle remain local. The offline bundle includes five policies, the inference runner and a replay example. It does not modify the live advisor.

~~~sh
uv run --locked python g125_collect.py 6
uv run --locked --with torch python g125_train.py
uv run --locked python g125_play.py 5 binary practice parent joint survival
uv run --locked python g125_events.py 2 binary practice parent joint survival report
uv run --locked python g125_opportunity.py 5
for step in signal coverage held audit report release
do
  uv run --locked --with torch python "g125_${step}.py"
done
~~~
