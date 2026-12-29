# SpireJoy · Scratch 84

**The new draft loss improved local choices but hurt Ironclad survival.** In 1,000 paired starts per hero, Full cleared the first boss 81 times as Ironclad and 30 times as Silent. Strict cleared it 106 and 34 times. The win-only control cleared it 45 and 28 times. None of the ten settings won a complete run. The fraction of wins rated as highlights remains undefined. This checkpoint is for offline research.

[Experiment plan](spirejoy/GRAPH84_PLAN.md) · [Full research report](spirejoy/GRAPH84.md) · [Results](spirejoy/results/graph84.json) · [Draft analysis](spirejoy/results/graph84-transfer.json)

## Architecture

~~~text
POLICY    Each [box] is a token. One model serves both heroes.

 Build    [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
          [take C+] [take D] [take E] [skip]
 Combat   [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice   [combat state ...] [discard Y] [discard Z]

 Each token    32 categorical fields     210 numeric fields + 48 static features
             ID, type, section, pool         symlog → Linear(48) → SiLU → Linear(32)
                            \                /
                       [x0] [x1] ... [xn]    width 32
                                  |
                    Shared Transformer block 1
                   /                            \
         Build block 2B                      Combat block 2C
              RMSNorm                              RMSNorm
     [option i] [global] [kind i]        [option i] [global] [kind i]
             Build head z                       Combat head u
                /      \                               |
        softmax(z)    z + graph bias g          public search bonus
            |             |                    average clipped gap over 3 worlds
        total take    softmax over cards at T         |
            |             |                    softmax(u + bonus)
            |─────── × ───┘
      [skip]      [C+] [D] [E]

 Draft only. T = 1 in stage 1, T = 0.35 in stage 2 and evaluation.
 Non-card actions keep their softmax(z) probabilities.

 Search    In each world, cap the gap to its best action at 108.
           Divide the negative mean gap by 12, then subtract
           its maximum across actions. Execute the first move only.

 Block     U = RMSNorm(X)                        2 heads × 16
           Q = U Wq, K = U Wk, V = U Wv
           Y = X + SelfAttention(Q, K, V)
           H = Y + SwiGLU(RMSNorm(Y))            32 → 80 → 32
 Head      wᵀ SiLU(Wo option + Wg global + Wk kind + b) + c

REWARD     Completed combat logs → separate, fixed JoyRM → J
           Run outcome → W

TRAINING   Scratch weights → 64 batches J/2 → 64 batches (J+W)/2
                     shared gradients from both towers

 Stage 2    [A]   [B]   [C]   [skip]    All legal options
             |     |     |      |
             Four matched continuations per option
               /                        \
    All four incl. factual             Three alternate streams only
              |                                      |
   PPO + paired ranking               Soft targets over terminal returns
              |                                      |
   Projected action probabilities     Cross-entropy with raw softmax(z)
              |                                      |
    PPO and KL penalties               Full and Bare only, no graph bias
    paired combat and draft losses      Current menus + up to 22 replays
               \                         /
                 Same clipped Adam update
~~~

The two heroes share one policy with 209,810 trainable parameters. The first Transformer block is shared. The second block and action head specialize in combat or build decisions. The directed graph adjusts the conditional distribution over offered cards only. The actor sets the overall probability of taking a card.

## Training

Each stage has 64 batches of 32 main episodes. The first stage starts at floor one and uses terminal J/2 even for losses. The second stage uses (J+W)/2 and includes 20 starts per batch restored from simulator-generated prefixes. W denotes a full clear. The independent [rule model](spirejoy/joyrm/settled30.py) averages combat scores with weights of 35% on peak damage, 30% on resource chains, 20% on productive draw and 15% on reuse.

Full adds [menu cross-entropy](spirejoy/g84_policy.py) with weight 0.08 to stage two. Every sampled draft forks all legal actions. PPO uses four continuations per action. Only three new streams form the auxiliary soft targets at temperature 0.015. The student predicts them at temperature 1 without an external graph offset. Up to 22 older self-play menus per update supplement new ones. No author weights, human gameplay choices, named-card bonuses, deck-size incentives, skip bonuses or HP rewards enter this training.

## Paired A10 evaluation

Each arm plays 1,000 fresh starts per hero. Act columns count boss clears. The fixed Pulse threshold defines a proxy-positive win. A dash denotes an undefined rate. Final card counts include losses.

Win optimizes only W. Base ends after pretraining. Strict uses two stages without the new loss. Bare trains Full with graph weights zero. Off and Control remove the graph at inference from Full and Strict respectively. Boost multiplies Full's graph offset by four. Cold and Sharpen set combat temperature to 0.3 on Full and Strict respectively.

| Hero | Arm | Act 1 | Act 2 | Run wins | Proxy wins / starts | Proxy wins / wins | Mean J | Skip | Cards |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 45 | 0 | 0.0% (0/1000) | 0.0% | — | 0.1797 | 23.5% | 16.4 |
| Ironclad | base | 81 | 3 | 0.0% (0/1000) | 0.0% | — | 0.1998 | 9.4% | 17.9 |
| Ironclad | strict | 106 | 3 | 0.0% (0/1000) | 0.0% | — | 0.2086 | 8.8% | 18.4 |
| Ironclad | full | 81 | 4 | 0.0% (0/1000) | 0.0% | — | 0.2120 | 15.4% | 17.6 |
| Ironclad | bare | 78 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2043 | 15.7% | 17.5 |
| Ironclad | control | 93 | 4 | 0.0% (0/1000) | 0.0% | — | 0.2049 | 8.7% | 18.2 |
| Ironclad | off | 74 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2115 | 15.5% | 17.4 |
| Ironclad | boost | 96 | 4 | 0.0% (0/1000) | 0.0% | — | 0.2111 | 15.4% | 17.7 |
| Ironclad | sharpen | 130 | 2 | 0.0% (0/1000) | 0.0% | — | 0.2156 | 8.5% | 18.7 |
| Ironclad | cold | 119 | 3 | 0.0% (0/1000) | 0.0% | — | 0.2227 | 15.9% | 17.9 |
| Silent | win | 28 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2058 | 24.0% | 17.9 |
| Silent | base | 36 | 1 | 0.0% (0/1000) | 0.0% | — | 0.2360 | 9.3% | 18.9 |
| Silent | strict | 34 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2476 | 9.0% | 19.1 |
| Silent | full | 30 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2565 | 15.3% | 18.5 |
| Silent | bare | 34 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2516 | 14.4% | 18.7 |
| Silent | control | 33 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2416 | 8.7% | 19.0 |
| Silent | off | 26 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2589 | 15.0% | 18.5 |
| Silent | boost | 31 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2530 | 15.4% | 18.5 |
| Silent | sharpen | 56 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2507 | 8.6% | 19.3 |
| Silent | cold | 35 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2608 | 14.7% | 18.7 |

## Drafts and execution

| Hero | Card | Community | Win | Strict | Full | Off | Bare |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Bloodletting | 57.3% | 34.5% (61/177) | 56.8% (117/206) | 60.9% (120/197) | 62.6% (114/182) | 49.7% (97/195) |
| Ironclad | Juggling | 11.1% | 28.3% (51/180) | 17.2% (34/198) | 16.9% (33/195) | 12.2% (24/197) | 8.9% (18/202) |
| Ironclad | Stoke | 49.7% | 15.0% (3/20) | 25.7% (9/35) | 32.3% (10/31) | 27.8% (10/36) | 26.7% (8/30) |
| Ironclad | Thrash | 39.7% | 20.0% (4/20) | 14.7% (5/34) | 15.6% (5/32) | 25.0% (8/32) | 39.1% (9/23) |
| Silent | Acrobatics | 45.0% | 36.8% (68/185) | 50.5% (94/186) | 48.4% (91/188) | 42.5% (79/186) | 36.7% (65/177) |
| Silent | Adrenaline | 76.0% | 17.6% (3/17) | 66.7% (10/15) | 43.8% (7/16) | 64.7% (11/17) | 58.3% (7/12) |
| Silent | Corrosive Wave | 13.0% | 40.0% (6/15) | 40.0% (6/15) | 36.8% (7/19) | 20.0% (3/15) | 7.1% (1/14) |
| Silent | Envenom | 28.1% | 38.5% (5/13) | 53.8% (7/13) | 44.4% (4/9) | 22.2% (2/9) | 17.6% (3/17) |
| Silent | Grand Finale | 3.7% | 9.5% (2/21) | 17.6% (3/17) | 5.0% (1/20) | 18.8% (3/16) | 14.3% (3/21) |
| Silent | Master Planner | 15.2% | 20.0% (4/20) | 17.6% (3/17) | 10.5% (2/19) | 5.3% (1/19) | 16.7% (4/24) |
| Silent | Prepared | 37.7% | 35.4% (163/461) | 57.3% (263/459) | 63.5% (290/457) | 61.5% (286/465) | 48.4% (227/469) |

Counts give takes per offer. The [historical community panel](spirejoy/results/graph15.json) covers solo A10, simulator version 0.111.0. Floor, deck and offer distributions differ. The graph is from v0.115.0 and some relations may be missing. The panel is used for reporting only.

On 128 independent menus per hero with inference graph weights zeroed, the new actor changed 42 Ironclad and 23 Silent top choices compared with the corresponding Strict control. Holding the later policy fixed, the expected return from card ranking improved by 0.00205 and 0.00232 respectively. The shift toward skipping cost 0.00051 and 0.00067. Improvements did not transfer reliably to the last draft before the Act 2 boss.

Only 10 of 320 Ironclad training menus and none of 320 Silent menus saw different clear rates across options. The win-only run made 18 effective optimizer steps across both stages, compared with 256 each for Full and Strict. Every setting used one training seed. The Silent picked Master Planner twice in 19 offers with no verified enchantment payoff. The Ironclad compressed its active pool to eight cards or fewer after an active exhaust in three of 346 boss fights, with no confirmed follow-up replay of the same damaging card. See [the gradient analysis](spirejoy/results/graph84-pressure.json), [execution audit](spirejoy/results/graph84-settlement.json) and [post-training graph test](spirejoy/results/graph84-rank.json).

## Reproduction

From [spirejoy](spirejoy/) in the local research simulator environment, prepare the self-play starts and train a fresh model with checkpoint reads disabled.

~~~sh
mkdir -p runs/g82 runs/g84
gzip -dc results/graph82-plan.json.gz > runs/g82/plan.json
uv run --locked --with torch python g84_train.py full 4
~~~

See [the paired evaluation and offline packaging commands](spirejoy/GRAPH84.md#reproduction). GitHub contains code and aggregate evidence. The local macOS research bundle includes the CPU runner and policy weights. The live advisor is unchanged.
