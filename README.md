# SpireJoy · Scratch 126

An offline A10 research policy for Ironclad and Silent. One Transformer reads the player's visible state. Build and Combat have separate second blocks and action heads. A directed graph changes the relative probabilities of cards in reward menus. A standalone rule model scores realized combat effects after each run.

**All five policies had zero full wins in 10,000 paired A10 runs.** The joint policy cleared Act 2 in 10 Ironclad and zero Silent runs. The matched progress-only arm cleared it in 8 and 3 runs, respectively. Neither hero showed a clear improvement in the run-average effect score. Silent regressed against the shared parent, from 0.2893 to 0.2817 in mean effect score. The joint policy is an offline research candidate.

At 121 fixed draft decisions, disabling the graph changed 62 first choices. Training changed five relative to the parent. For 104 of 230 training groups with draft actions, some siblings never reached a draft. The current trajectory advantage can give later picks credit for earlier combat outcomes. [Credit diagnostic](spirejoy/results/graph126-credit.json) · [Repeated outcomes](spirejoy/results/graph126-reliability.json)


[Detailed report](spirejoy/GRAPH126.md) · [Training](spirejoy/results/graph126-training.json) · [Terminal model](spirejoy/joyrm/frontier126.py) · [Full runs](spirejoy/results/graph126.json) · [Continuation tests](spirejoy/results/graph126-transfer.json) · [Graph diagnostics](spirejoy/results/graph126-held.json)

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

 FIT        [Identical battle entry with exact action prefix]
                   [Stream 1] [Stream 2] [Stream 3] [Stream 4]
                                      │
                      Independent terminal rule model
                     ╱                                  ╲
            S = progress                          T = effect score
                     │                                   │
                  standardize sibling differences by hero
                    │                       │
               PPO on S             PPO on normalized (S + T)
               survival                       joint
                    └── same fork loss on every legal draft option
                        same frozen graph, routing and search settings
~~~

## Training

All policy checkpoints descend from a [verified random initialization](spirejoy/results/graph103-origin.json). The binary reference learns from full wins alone. The practice reference uses 64 batches with only the combat effect score and 64 with effects plus a full win bonus. Their optimization budgets differ. The parent continues self-play from the two-stage policy. All models use this project's own learned weights.

Both candidates start at that same parent. From 400 archived Act 2 encounters, four independent continuations per state produce 633 groups as the hardest newly reached losses are revisited. Forced actions never enter the loss. Each branch contributes at most ten combat decisions and all eligible build decisions. Both arms receive the same 256 draft menus with all 1,035 legal options, including Skip, evaluated on three random streams each.

The survival arm scores a terminal win, first battle clearance and four-battle progress with weights of 40%, 30% and 30%. The joint arm adds a standardized effect signal from the entry fight and the mean over the entire suffix in equal parts. The rule score per battle combines effective burst, resource chains, extra draws and productive reuse with weights of 35%, 30%, 20% and 15%. There is no reward for card names, graph agreement, deck size, skipping or remaining HP. Human actions never enter the loss.

Each arm uses 160 Adam steps, a clipped policy ratio in [0.8, 1.2] and a KL penalty of 0.05 to the sampling policy. The policy losses for combat, draft and other trainable actions carry 50%, 25% and 15%. The remaining 10% distills matched draft continuations. The graph, navigation and embeddings are frozen.

## Fresh A10 starts

Each policy plays the same 1,000 openings per hero from floor one. A proxy joy win requires victory with a run-average rule score J of at least 0.70. A dash means the ratio is undefined. Streak measures productive sequences of up to four consecutive battles per act. Human enjoyment is uncalibrated.

| Hero | Policy | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | J | Streak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 86 | 5 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1856 | 0.0736 |
| Ironclad | practice | 169 | 18 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2312 | 0.1058 |
| Ironclad | parent | 259 | 54 | 10 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2438 | 0.1219 |
| Ironclad | survival | 250 | 46 | 8 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2405 | 0.1186 |
| Ironclad | joint | 262 | 40 | 10 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2432 | 0.1217 |
| Silent | binary | 40 | 4 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2177 | 0.0803 |
| Silent | practice | 78 | 6 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2793 | 0.1095 |
| Silent | parent | 152 | 19 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2893 | 0.1259 |
| Silent | survival | 158 | 18 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2795 | 0.1218 |
| Silent | joint | 156 | 11 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2817 | 0.1229 |

## Draft behavior

Selections over reward menus offering the card. Skip uses all menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) covers standard solo A10 runs on v0.111.0 and is used only for evaluation. Route and survival change which cards are offered. [Counts](spirejoy/results/graph126-choices.json) · [Usage](spirejoy/results/graph126-usage.json) · [Combat events](spirejoy/results/graph126-events.json)

| Reward menu | Community | binary | practice | parent | survival | joint |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 40.9% (83/203) | 56.6% (128/226) | 52.3% (136/260) | 48.2% (119/247) | 50.2% (126/251) |
| Ironclad · Juggling | 11.1% (1571/14151) | 22.2% (47/212) | 15.8% (39/247) | 23.6% (65/276) | 23.2% (67/289) | 23.4% (68/291) |
| Ironclad · Stoke | 49.7% (2782/5602) | 29.6% (8/27) | 18.4% (7/38) | 23.4% (15/64) | 11.1% (6/54) | 19.6% (10/51) |
| Ironclad · Thrash | 39.7% (2213/5572) | 32.0% (8/25) | 21.4% (9/42) | 31.7% (13/41) | 29.5% (13/44) | 33.3% (16/48) |
| Ironclad · Skip | — | 23.8% (1535/6454) | 8.5% (655/7705) | 6.8% (580/8564) | 7.5% (629/8439) | 8.1% (693/8563) |
| Silent · Acrobatics | 45.0% (4977/11060) | 40.6% (65/160) | 51.1% (90/176) | 45.6% (93/204) | 38.4% (81/211) | 40.5% (79/195) |
| Silent · Adrenaline | 76.0% (3707/4877) | 29.6% (8/27) | 40.0% (12/30) | 46.5% (20/43) | 40.0% (12/30) | 37.9% (11/29) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 16.7% (2/12) | 29.2% (7/24) | 36.7% (11/30) | 38.7% (12/31) | 32.4% (11/34) |
| Silent · Envenom | 28.1% (1372/4886) | 20.0% (5/25) | 37.9% (11/29) | 47.7% (21/44) | 46.3% (19/41) | 51.1% (24/47) |
| Silent · Grand Finale | 3.7% (183/4907) | 21.7% (5/23) | 16.1% (5/31) | 31.4% (11/35) | 34.0% (16/47) | 24.3% (9/37) |
| Silent · Master Planner | 15.2% (736/4847) | 41.2% (7/17) | 37.0% (10/27) | 34.1% (14/41) | 41.5% (17/41) | 33.3% (13/39) |
| Silent · Prepared | 37.7% (12205/32390) | 34.0% (174/512) | 58.7% (339/578) | 55.2% (349/632) | 51.3% (318/620) | 52.7% (328/622) |
| Silent · Skip | — | 23.9% (1417/5918) | 7.0% (454/6501) | 8.0% (583/7275) | 10.6% (772/7271) | 10.6% (774/7312) |

## Reproduction

Run under `spirejoy/` with local roll122 and roll122salt binaries, the graph, self-trained checkpoints, archived entry states and fixed menus. This repository publishes code and aggregate results. The Apple Silicon bundle contains the five policies and a replay runner. The live advisor remains unchanged.

~~~sh
uv run --locked python g126_collect.py 6
uv run --locked python g126_bank.py 4
uv run --locked --with torch python g126_train.py
uv run --locked python g126_play.py 5 binary practice parent joint survival
uv run --locked python g126_events.py 2 binary practice parent joint survival report
uv run --locked python g126_transfer.py 4
uv run --locked python g126_cross.py 3
uv run --locked python g126_recheck.py 2
uv run --locked --with torch python g126_grade.py 4
for step in signal credit reliability audit report release
do
  uv run --locked --with torch python "g126_${step}.py"
done
~~~
