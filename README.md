# SpireJoy · Scratch 87

**No full clears in 1,000 paired A10 starts per hero.** The four-stream policy cleared the first boss 91 times as Ironclad and 20 as Silent. The single-stream control did so 104 and 34 times. Using more continuations produced more training labels without improving full runs. This is an offline research checkpoint.

[Study plan](spirejoy/GRAPH87_PLAN.md) · [Results and analysis](spirejoy/GRAPH87.md) · [Paired outcomes](spirejoy/results/graph87.json) · [Policy checkpoints](spirejoy/results/graph87-evolution.json) · [Graph use](spirejoy/results/graph87-conflict.json)

## Architecture

~~~text
INPUT    Each bracket represents one token. Both heroes share the weights.

 Build   [hero, floor, HP, gold] [map node] [current boss] [deck card ×2]
         [upgraded deck card] [relic] [potion] [take A] [take B+] [take C] [skip]
 Combat  [hero, energy] [enemy] [power] [hand card] [pile] [play X] [end turn]
 Choice  [combat state ...] [discard Y] [discard Z]

 EACH TOKEN  categorical fields (up to 32)    210 numbers + 48 static features
                ID, type, section, pool        symlog → Linear(48) → SiLU → Linear(32)
                                 \            /
                            [x0] [x1] ... [xn]    width 32
                                     │
                         Shared Transformer Block 1
                          /                        \
           Build Transformer Block 2B       Combat Transformer Block 2C
                       RMSNorm                       RMSNorm
           [option i] [global] [kind i]     [option i] [global] [kind i]
                    Build head z                 Combat head u
                     /         \                         │
       total take & skip    card scores + g      scores + search bonus
             softmax       cards-only softmax            softmax
                 │               │                       │
           [skip] [take mass × card probabilities]  [play X] [end turn]

 Block    U = RMSNorm(X)             2 heads × 16
          Q = U Wq, K = U Wk, V = U Wv
          Y = X + SelfAttention(Q, K, V)
          H = Y + SwiGLU(RMSNorm(Y))   32 → 80 → 32
 Head     wᵀ SiLU(Wo option + Wg global + Wk kind + b) + c

 TRAINING ONLY
          Random weights ── 64 batches J/2 ── 64 batches (J+W)/2
          Independent JoyRM reads combat events at the end of each run.
          W is the run result. J is also defined for losses.

          Stage 2 only, at sampled combat positions
          [play X] [play Y] [end turn]    all legal moves at the same state
                 │      │       │
                 4 paired continuations per move
                 ├─ first stream → standard fork update
                 └─ all streams → net fight-win gaps → loss on raw u
~~~

The 209,810-parameter policy uses a shared first self-attention block and separate build and combat blocks. Both heroes train together. Each token encodes applicable entity fields. The directed graph changes conditional card preferences while preserving total take probability at each menu. Public-state search adjusts combat logits. Sampling and PPO recomputation include the same adjustments.

## Training

The policy starts from random weights. The run resumes the project's own verified 64-batch pretraining checkpoint and Adam state. An independent [rule model](spirejoy/joyrm/settled30.py) scores each battle with 35% peak effective output, 30% realized links, 20% productive draws and 15% supported reuse. The terminal score J averages these scores across all fights, including losses. Stage 1 receives J/2 and Stage 2 receives (J+W)/2. Only full clears set W to one. The control receives W throughout.

Stage 2 uses 64 batches of 16 paired starts. The selected combat positions are the seventh multi-action decisions in first elites or third ordinary encounters from simulator self-play. The model takes over from a prefix without imitating its actions. Each selected menu covers every legal move. Combat supervision aggregates four paired continuations per move by net differences in local fight wins. A separate conditional card ranking loss uses terminal rewards from three additional streams. Neither loss uses author weights, human action labels, card targets, graph compliance, HP, skips or deck-size rewards.

## Held-out A10 results

| Policy | Hero | Boss 1 reached | Act 1 clear | Act 2 clear | Wins | Highlight wins | Among wins | Mean J | Skip | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 267 | 61 | 2 | 0 (0.0%) | 0/1000 | — | 0.182 | 24.2% | 0 |
| binary | Silent | 142 | 23 | 0 | 0 (0.0%) | 0/1000 | — | 0.201 | 23.7% | 0 |
| base | Ironclad | 308 | 89 | 2 | 0 (0.0%) | 0/1000 | — | 0.203 | 9.7% | 0 |
| base | Silent | 173 | 30 | 1 | 0 (0.0%) | 0/1000 | — | 0.232 | 10.4% | 0 |
| fight | Ironclad | 382 | 106 | 3 | 0 (0.0%) | 0/1000 | — | 0.219 | 8.9% | 0 |
| fight | Silent | 205 | 35 | 0 | 0 (0.0%) | 0/1000 | — | 0.255 | 8.9% | 0 |
| middle | Ironclad | 346 | 104 | 4 | 0 (0.0%) | 0/1000 | — | 0.220 | 9.4% | 0 |
| middle | Silent | 188 | 34 | 0 | 0 (0.0%) | 0/1000 | — | 0.261 | 8.7% | 0 |
| full | Ironclad | 355 | 91 | 4 | 0 (0.0%) | 0/1000 | — | 0.219 | 8.2% | 0 |
| full | Silent | 171 | 20 | 0 | 0 (0.0%) | 0/1000 | — | 0.258 | 8.7% | 0 |
| off | Ironclad | 350 | 86 | 2 | 0 (0.0%) | 0/1000 | — | 0.220 | 8.6% | 0 |
| off | Silent | 181 | 20 | 0 | 0 (0.0%) | 0/1000 | — | 0.259 | 8.2% | 0 |
| boost | Ironclad | 344 | 98 | 4 | 0 (0.0%) | 0/1000 | — | 0.216 | 8.2% | 0 |
| boost | Silent | 187 | 34 | 0 | 0 (0.0%) | 0/1000 | — | 0.256 | 8.7% | 0 |
| cold | Ironclad | 356 | 106 | 3 | 0 (0.0%) | 0/1000 | — | 0.222 | 8.7% | 0 |
| cold | Silent | 212 | 33 | 0 | 0 (0.0%) | 0/1000 | — | 0.269 | 7.7% | 0 |

Each row uses the same 1,000 floor-one openings per hero. Highlight wins require a clear and J ≥ 0.70. A dash means no wins. Human enjoyment was not measured. Binary trains on wins alone. Base is the end of joy pretraining. Fight uses combat entrances. Middle takes over later but uses only the first stream for combat supervision. Full uses four. Off and Boost turn Full's graph off or scale it fourfold at inference. Cold uses combat temperature 0.3.

## Drafts and execution

| Card | Community | binary | middle | full |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 37.3% (69/185) | 62.3% (129/207) | 64.5% (136/211) |
| Juggling | 11.1% | 21.1% (38/180) | 18.8% (37/197) | 13.3% (27/203) |
| Stoke | 49.7% | 22.7% (5/22) | 21.4% (6/28) | 37.0% (10/27) |
| Thrash | 39.7% | 20.0% (5/25) | 6.1% (2/33) | 10.8% (4/37) |
| Acrobatics | 45.0% | 34.5% (60/174) | 58.5% (103/176) | 56.8% (100/176) |
| Adrenaline | 76.0% | 30.8% (4/13) | 43.8% (7/16) | 57.1% (8/14) |
| Corrosive Wave | 13.0% | 38.9% (7/18) | 68.8% (11/16) | 64.3% (9/14) |
| Envenom | 28.1% | 35.7% (5/14) | 52.2% (12/23) | 33.3% (5/15) |
| Grand Finale | 3.7% | 37.5% (3/8) | 33.3% (5/15) | 28.6% (4/14) |
| Master Planner | 15.2% | 42.9% (6/14) | 31.6% (6/19) | 33.3% (5/15) |
| Prepared | 37.7% | 36.0% (160/444) | 66.1% (320/484) | 63.7% (309/485) |

Each cell gives picks per offer. The [aggregate solo A10 community panel](spirejoy/results/graph15.json) serves as an external reference. Routes and survival change which cards appear. Small offer counts limit interpretation.

At the eighth Act 1 draft, Full averaged 1.15 more cards as Ironclad and 1.08 more as Silent than Binary on shared survivors. Removing the directed graph changed the top recommendation on 29 of 128 held-out Ironclad menus and 23 of 128 Silent menus. Quadrupling its weight improved Silent first-boss clears from 20 to 34 without improving mean J.

Full took Master Planner five times and played it in three runs. [One replay](spirejoy/results/graph87-full-cases.json) confirmed a delayed discard trigger that converted into five spent block and two draws. In 370 Ironclad boss fights, three decks reached an active pool of eight or fewer cards after exhausting originals. Two of those showed a damaging redraw and replay. No claim of reliable synergy follows from these small counts.

## Reproduction

See the [simulation setup and commands](spirejoy/GRAPH87.md#reproduction). The repository includes code, aggregate evidence and a compressed schedule of simulator prefixes. A local offline bundle contains the policies and an Apple Silicon runner. The live advisor is unchanged.
