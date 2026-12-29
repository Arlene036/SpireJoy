# SpireJoy · Scratch 86

**No full clears in 1,000 fresh A10 openings per hero.** The scratch policy beat the first boss 90 times as Ironclad and 37 as Silent. The matched win-only control did so 55 and 22 times. Only two Ironclad runs and no Silent runs cleared the second boss under the main policy. The share of wins rated as highlights is undefined. This is an offline research checkpoint.

[Study plan](spirejoy/GRAPH86_PLAN.md) · [Methods and results](spirejoy/GRAPH86.md) · [Paired runs](spirejoy/results/graph86.json) · [Fixed-menu probes](spirejoy/results/graph86-audit.json) · [Graph use](spirejoy/results/graph86-conflict.json)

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

TRAINING   Random policy  →  64 batches J/2  →  64 batches (J+W)/2

              Swept menus, all legal options, common random streams
                    |                                |
             [card A] [card B] [skip]         [play X] [end turn]
                 4 streams per option          1 stream per option
                    |                                |
               Next fight outcome            Current fight outcome
                    |                                |
            pair loss on raw z                pair loss on raw u
               weight 0.02                       weight 0.03
                    └───────────────┬────────────────┘
                   shared update with joint PPO
                       and card-only CE (0.08)
~~~

A 209,810-parameter policy shares the first self-attention block between both heroes and both towers. Each input token encodes the applicable entity fields. Static features cover part of a card’s effects. The directed graph contributes to the conditional choice among cards. It leaves the total probability of taking a card unchanged on a fixed menu. The combat tower uses a public-state search adjustment. Sampling and PPO recomputation use the same adjustments.

## Training

Random initialization, joint Ironclad and Silent training, no pretrained policy. An independent [rule model](spirejoy/joyrm/settled30.py) scores each battle with 35% peak output, 30% realized resource links, 20% productive draws and 15% supported reuse. J averages these scores over the completed run, including losses. Stage 1 receives J/2. Stage 2 receives (J+W)/2, where W is a full clear. Both stages use 64 batches of 16 paired starts. The win-only control receives W throughout.

During fine-tuning, each hero takes over 64 distinct first-elite positions and 64 distinct Act 2 entrances from self-play. Prefixes supply states only. At sampled forks all legal options are tried. The model learns a conditional card ranking from three additional continuations and two auxiliary rankings from current or next fight outcomes. The latter include skip on draft menus. The training objective contains no human action labels or direct rewards for specific cards, deck size, skips, graph agreement or remaining HP.

## Held-out A10 results

| Hero | Variant | First boss | Second boss | Clears | J ≥ .70 and clear | Mean J | Skip rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 55 | 3 | 0 | 0 | 0.178 | 24.1% |
| Ironclad | full | 90 | 2 | 0 | 0 | 0.209 | 10.7% |
| Ironclad | off | 72 | 2 | 0 | 0 | 0.208 | 10.8% |
| Ironclad | boost | 86 | 2 | 0 | 0 | 0.207 | 10.5% |
| Ironclad | cold | 102 | 3 | 0 | 0 | 0.213 | 10.6% |
| Silent | binary | 22 | 0 | 0 | 0 | 0.209 | 23.8% |
| Silent | full | 37 | 0 | 0 | 0 | 0.257 | 8.6% |
| Silent | off | 32 | 0 | 0 | 0 | 0.260 | 8.4% |
| Silent | boost | 40 | 0 | 0 | 0 | 0.253 | 8.5% |
| Silent | cold | 54 | 1 | 0 | 0 | 0.270 | 8.7% |

Each row uses the same 1,000 openings per hero. Binary is the matched win-only control. Off and Boost change graph weight at inference to zero and four times the default. Cold changes only combat temperature to 0.3. All evaluation runs start at floor one. J is a rule proxy. No human rating was collected.

## Drafts and execution

| Hero | Card | Community | binary | full | off |
| --- | --- | --- | --- | --- | --- |
| Ironclad | Bloodletting | 57.3% (7557/13184) | 36.8% (64/174) | 62.4% (123/197) | 53.6% (103/192) |
| Ironclad | Juggling | 11.1% (1571/14151) | 22.6% (37/164) | 13.8% (27/195) | 13.5% (26/193) |
| Ironclad | Stoke | 49.7% (2782/5602) | 23.3% (7/30) | 34.6% (9/26) | 50.0% (13/26) |
| Ironclad | Thrash | 39.7% (2213/5572) | 8.3% (1/12) | 32.0% (8/25) | 36.8% (7/19) |
| Silent | Acrobatics | 45.0% (4977/11060) | 30.2% (45/149) | 44.6% (74/166) | 37.4% (61/163) |
| Silent | Adrenaline | 76.0% (3707/4877) | 25.0% (5/20) | 46.2% (12/26) | 42.3% (11/26) |
| Silent | Corrosive Wave | 13.0% (617/4748) | 54.5% (6/11) | 41.7% (5/12) | 23.1% (3/13) |
| Silent | Envenom | 28.1% (1372/4886) | 23.5% (4/17) | 31.8% (7/22) | 5.3% (1/19) |
| Silent | Grand Finale | 3.7% (183/4907) | 54.5% (6/11) | 21.4% (3/14) | 8.3% (1/12) |
| Silent | Master Planner | 15.2% (736/4847) | 21.1% (4/19) | 16.7% (3/18) | 15.8% (3/19) |
| Silent | Prepared | 37.7% (12205/32390) | 35.4% (175/494) | 64.5% (318/493) | 63.2% (301/476) |

The community sample contains [historical solo A10 aggregates](spirejoy/results/graph15.json). Each entry shows picks per offer. Differing survival and routes affect which cards appear. Small denominators limit comparisons.

At the eighth Act 1 draft, the policy held 1.12 more cards for Ironclad and 1.45 more for Silent than the matched control on the subset of openings where both got that far. Removing graph bias changed the top action on 34 of 128 fixed Ironclad menus and 29 of 128 Silent menus. Fourfold bias did not reliably improve survival.

In [one Silent replay](spirejoy/results/graph86-full-cases.json), Master Planner was played on turn 5 of the first boss encounter. On turn 10, Prepared drew and discarded a Defend that played automatically and granted five block. A later unlogged balance change broke attribution for consumed block. Among 346 Ironclad boss fights, three reached eight or fewer active cards after exhausting original cards and one showed a confirmed redraw and replay of the same damaging card.

## Reproduction

Use the [local simulation environment and commands](spirejoy/GRAPH86.md#reproduction). The repository includes the training code, aggregate results and compressed simulator prefixes. The local offline bundle includes the trained policies and an Apple Silicon runner. The live advisor is unchanged.
