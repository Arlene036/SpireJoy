# SpireJoy · Scratch 85

**The scratch policy cleared the first boss in 108 of 1,000 Ironclad runs and 46 of 1,000 Silent runs.** The matched win-only control cleared it 57 and 25 times. Only two Rank runs reached Act 3. Across all twelve settings no run cleared the game from floor one. The share of wins rated as highlights is undefined. This is an offline research checkpoint.

[Experiment plan](spirejoy/GRAPH85_PLAN.md) · [Methods and findings](spirejoy/GRAPH85.md) · [Paired results](spirejoy/results/graph85.json) · [Knowledge graph audit](spirejoy/results/graph85-conflict.json)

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

 Stage 2   [A]   [B]   [C]   [skip]         One sampled draft
            |     |     |      |
           Four matched continuations for every legal action
                     /                       \
              All four streams               Streams 2, 3, 4
              [A] [B] [C] [skip]             [A] [B] [C] only
                      |                           |
           Joint PPO and paired loss          Rank or Late   Soft targets
           KL to frozen stage 1               Flat           Uniform targets
                      |                           |
             Projected distribution           Raw card logits, no graph
                      |                           |
                   L_joint                 0.08 × CrossEntropy
                       \                         /
                         One joint Adam update
~~~

One policy with 209,810 trainable parameters serves Ironclad and Silent. Its first Transformer block is shared. Build and combat have separate second blocks and action readouts. Each token uses the applicable fields. Static card features encode selected properties, including cost and targeting, with incomplete coverage of conditional effects.

The directed [knowledge graph](spirejoy/knowledge/README.md) adds 1.2 times unmet demand plus 0.8 times existing support **within the conditional card distribution**. The network controls the total probability of taking a card. The graph affects both collection and policy updates. Its coefficients stay fixed. The rule model sees the resulting combat events and never grades agreement with the graph.

## Training

Each stage has 64 batches of 32 main episodes. The first stage starts at floor one and uses terminal J/2 even for losses. The second stage uses (J+W)/2 and includes 20 starts per batch restored from simulator-generated prefixes. W denotes a full clear. The independent [rule model](spirejoy/joyrm/settled30.py) averages combat scores with weights of 35% on peak damage, 30% on resource chains, 20% on productive draw and 15% on reuse.

Rank adds [conditional cross-entropy](spirejoy/g85_policy.py) with weight 0.08 to stage two. Every sampled draft forks all legal actions. PPO uses four continuations per action. Three fresh streams form the soft targets at temperature 0.015. Only card options enter the additional loss. It uses the raw neural logits with a temperature of 1. Up to 22 earlier self-play menus supplement new examples in each batch. Human gameplay decisions, author checkpoints, individual card bonuses, deck size, skips and remaining HP supply no training targets.

Win receives the binary outcome throughout. Base ends at pretraining. Strict omits replay cross-entropy. Full trains it over all legal actions. Flat uses uniform card targets. Late matches Rank with a subset of training restarts closer to the end of the run. Off and Control disable graph inference on Rank and Strict. Boost multiplies the Rank graph term by four. Cold and Sharpen set combat temperature to 0.3 on Rank and Strict.

## Paired A10 evaluation

Each arm uses the same 1,000 unseen starts per hero. Act columns count boss clears. A proxy win requires both victory and a passing score under the frozen Pulse evaluator. The conditional fraction is undefined without victories. Deck sizes include early deaths. Intervals in the full report reflect test starts only. This experiment uses one training initialization.

| Hero | Arm | Act 1 | Act 2 | Run wins | Proxy wins / starts | Proxy wins / wins | Mean J | Skip | Cards |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 57 | 1 | 0.0% (0/1000) | 0.0% | — | 0.1792 | 23.9% | 16.3 |
| Ironclad | base | 64 | 2 | 0.0% (0/1000) | 0.0% | — | 0.1998 | 9.8% | 17.8 |
| Ironclad | strict | 87 | 2 | 0.0% (0/1000) | 0.0% | — | 0.2064 | 8.6% | 18.1 |
| Ironclad | full | 79 | 3 | 0.0% (0/1000) | 0.0% | — | 0.2112 | 15.1% | 17.6 |
| Ironclad | flat | 80 | 3 | 0.0% (0/1000) | 0.0% | — | 0.2019 | 8.9% | 18.0 |
| Ironclad | rank | 108 | 2 | 0.0% (0/1000) | 0.0% | — | 0.2156 | 8.7% | 18.3 |
| Ironclad | late | 89 | 1 | 0.0% (0/1000) | 0.0% | — | 0.2169 | 9.1% | 18.2 |
| Ironclad | control | 70 | 1 | 0.0% (0/1000) | 0.0% | — | 0.2037 | 8.7% | 18.0 |
| Ironclad | off | 84 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2142 | 8.7% | 18.2 |
| Ironclad | boost | 105 | 3 | 0.0% (0/1000) | 0.0% | — | 0.2147 | 8.4% | 18.4 |
| Ironclad | sharpen | 116 | 3 | 0.0% (0/1000) | 0.0% | — | 0.2136 | 9.0% | 18.5 |
| Ironclad | cold | 124 | 2 | 0.0% (0/1000) | 0.0% | — | 0.2230 | 9.4% | 18.5 |
| Silent | win | 25 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2020 | 23.3% | 18.0 |
| Silent | base | 36 | 1 | 0.0% (0/1000) | 0.0% | — | 0.2368 | 9.5% | 19.1 |
| Silent | strict | 41 | 1 | 0.0% (0/1000) | 0.0% | — | 0.2436 | 9.0% | 19.2 |
| Silent | full | 24 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2495 | 15.6% | 18.5 |
| Silent | flat | 46 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2409 | 9.6% | 19.2 |
| Silent | rank | 46 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2533 | 9.1% | 19.2 |
| Silent | late | 43 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2590 | 8.4% | 19.3 |
| Silent | control | 33 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2416 | 9.0% | 19.2 |
| Silent | off | 28 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2515 | 9.1% | 19.2 |
| Silent | boost | 40 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2500 | 9.0% | 19.2 |
| Silent | sharpen | 38 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2495 | 9.4% | 19.5 |
| Silent | cold | 37 | 0 | 0.0% (0/1000) | 0.0% | — | 0.2614 | 9.2% | 19.3 |

## Drafts and execution

| Hero | Card | Community | Win | Strict | Full | Flat | Rank | Off | Boost | Late |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Bloodletting | 57.3% | 36.8% (60/163) | 49.0% (97/198) | 54.0% (109/202) | 48.0% (98/204) | 57.7% (127/220) | 51.6% (110/213) | 58.2% (124/213) | 62.1% (121/195) |
| Ironclad | Juggling | 11.1% | 25.5% (49/192) | 15.0% (33/220) | 12.8% (28/219) | 17.5% (35/200) | 10.4% (22/212) | 10.5% (22/209) | 18.3% (39/213) | 17.1% (36/211) |
| Ironclad | Stoke | 49.7% | 17.9% (5/28) | 27.8% (10/36) | 26.7% (8/30) | 20.6% (7/34) | 25.0% (10/40) | 48.7% (19/39) | 20.0% (7/35) | 24.2% (8/33) |
| Ironclad | Thrash | 39.7% | 23.5% (4/17) | 12.9% (4/31) | 14.8% (4/27) | 16.7% (5/30) | 13.2% (5/38) | 19.4% (6/31) | 13.5% (5/37) | 20.7% (6/29) |
| Silent | Acrobatics | 45.0% | 29.3% (46/157) | 47.9% (79/165) | 50.7% (76/150) | 50.3% (85/169) | 47.7% (71/149) | 33.1% (51/154) | 47.1% (73/155) | 49.7% (78/157) |
| Silent | Adrenaline | 76.0% | 28.6% (4/14) | 31.2% (5/16) | 35.7% (5/14) | 11.1% (2/18) | 61.5% (8/13) | 46.2% (6/13) | 36.4% (4/11) | 41.2% (7/17) |
| Silent | Corrosive Wave | 13.0% | 20.0% (3/15) | 41.2% (7/17) | 42.1% (8/19) | 75.0% (12/16) | 50.0% (12/24) | 50.0% (8/16) | 54.5% (12/22) | 42.1% (8/19) |
| Silent | Envenom | 28.1% | 15.4% (2/13) | 33.3% (6/18) | 17.6% (3/17) | 47.8% (11/23) | 33.3% (7/21) | 7.7% (1/13) | 45.0% (9/20) | 35.0% (7/20) |
| Silent | Grand Finale | 3.7% | 22.2% (4/18) | 17.4% (4/23) | 26.3% (5/19) | 8.0% (2/25) | 18.2% (4/22) | 17.6% (3/17) | 12.5% (3/24) | 9.1% (2/22) |
| Silent | Master Planner | 15.2% | 18.8% (3/16) | 33.3% (7/21) | 33.3% (4/12) | 38.1% (8/21) | 27.8% (5/18) | 15.4% (2/13) | 27.8% (5/18) | 29.0% (9/31) |
| Silent | Prepared | 37.7% | 31.7% (158/499) | 50.6% (260/514) | 62.5% (302/483) | 48.1% (250/520) | 58.4% (296/507) | 56.2% (282/502) | 54.5% (269/494) | 62.2% (323/519) |

Counts give takes per offer. The [historical community panel](spirejoy/results/graph15.json) covers solo A10, version 0.111.0. The simulator uses 0.111.0 and the graph uses 0.115.0. Floor, deck and offer distributions differ. Community statistics are for evaluation only.

With the same Rank weights, disabling the graph reduced first boss clears to 84 and 28. Quadrupling the graph term yielded 105 and 40. About half the independent draft menus had no differential graph signal. The effect at inference is measurable. Internalization of the graph during training remains unproven.

On fresh fixed menus, Rank improved expected terminal return over Flat by 0.00099 for Ironclad and 0.00160 for Silent with a common follow-up policy. Only seven Ironclad training menus and no Silent training menus supplied different clear rates between the card options used for ranking. Moving some restarts to the endgame supplied informative combat comparisons for Silent from a single start.

In [five Silent runs](spirejoy/results/graph85-rank-cases.json), Master Planner was playable after acquisition. It was played in two runs with no confirmed enchantment activation. In 378 Ironclad boss fights, the active pool fell to eight or fewer after active exhaust in five fights. Three had a confirmed redraw and replay of the same original damaging card. These are observable behaviors. No human enjoyment rating was collected.

## Reproduction

In the [local simulator environment](spirejoy/GRAPH85.md#reproduction) start a fresh training run from the spirejoy directory.

~~~sh
mkdir -p runs/g82 runs/g85
gzip -dc results/graph82-plan.json.gz > runs/g82/plan.json
uv run --locked --with torch python g85_train.py rank 4
~~~

[Evaluation and offline packaging](spirejoy/GRAPH85.md#reproduction) require the local simulator, matched controls and saved self-play diagnostics. GitHub contains source, aggregate results and simulator-generated training prefixes. The local Apple Silicon research bundle includes the CPU runner and trained policies. The live game advisor is unchanged.
