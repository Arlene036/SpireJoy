# SpireJoy · Scratch 88

**No full clears in 1,000 A10 starts per hero.** Ironclad cleared the first boss 109 times and Silent 35 times, compared with 56 and 24 under the scratch win-only control. Combat practice improved individual decisions early on but added no clear benefit over the same training data without extra practice. This is an offline research model.

[Study plan](spirejoy/GRAPH88_PLAN.md) · [Training and evaluation](spirejoy/GRAPH88.md) · [Paired results](spirejoy/results/graph88.json) · [Graph audit](spirejoy/results/graph88-conflict.json)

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

          Stage 2, combat decision in the simulator
          [play X]    [play Y]    [end turn]   ... all legal actions
              │           │            │
           clear?      clear?       clear?     one matched continuation
              └───────────┼────────────┘
              rank winning actions over losing actions
                          │
               raw combat scores u → local pair loss
          Full: 8 passes on 577 informative states before joint updates
          During those passes only 2C, combat norm and combat head learn.
~~~

One 209,810-parameter policy serves Ironclad and Silent. The shared first block processes public observations. The second block and action head specialize in deck building or combat. A directed graph adjusts the conditional card ranking while preserving the probability of skipping. Combat adds a score from search over possible hidden states. The graph and search also operate in the control runs.

## Training

Both stages start from the same scratch lineage. Stage one trains both towers for 64 batches with the independent terminal [JoyRM](spirejoy/joyrm/settled30.py). J combines burst (35%), effective links (30%), useful extra draws (20%) and reuse (15%). Losses also receive a score. Stage two continues from that checkpoint and its Adam state for 64 batches. W is one for a full clear and zero otherwise.

$$R_1=J/2,\quad R_2=(J+W)/2,\quad L_2=L_{\mathrm{joint}}+0.08L_{\mathrm{cards}}+0.03L_{\mathrm{battle}}.$$

The main update combines clipped PPO, paired continuations and regularization. Card ranking compares terminal returns. Combat ranking compares local fight outcomes for every legal action from the same state. Full also practices combat on 577 informative menus from 3,072 additional states before the joint updates. Only private combat parameters receive those 152 extra updates. No pretrained author weights, human decisions, named card incentives or rewards for HP, skips, deck size or graph agreement enter training.

## Evaluation

Each policy gets the same 1,000 A10 openings per hero. A highlight win requires a full clear and J of at least 0.70. A dash indicates an undefined fraction. J is a rule proxy. We have no human evaluation of these runs.

Binary uses terminal wins only. Base stops after stage one. Middle and Repeat compare one and four paired continuations at the original 256 combat states. Broad adds 768 independent states to Middle. Dense adds 3,072. Full adds the separate practice pass to Dense. Off and Boost vary graph strength at inference. Net removes combat search. Search removes the combat network scores.

| Policy | Hero | Boss 1 reached | Act 1 clear | Act 2 clear | Wins | Highlight wins | Among wins | Mean J | Skip | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 250 | 56 | 0 | 0 (0.0%) | 0/1000 | — | 0.183 | 23.0% | 0 |
| binary | Silent | 150 | 24 | 0 | 0 (0.0%) | 0/1000 | — | 0.203 | 24.1% | 0 |
| base | Ironclad | 310 | 82 | 0 | 0 (0.0%) | 0/1000 | — | 0.202 | 9.7% | 0 |
| base | Silent | 173 | 29 | 0 | 0 (0.0%) | 0/1000 | — | 0.230 | 10.3% | 0 |
| middle | Ironclad | 340 | 92 | 2 | 0 (0.0%) | 0/1000 | — | 0.218 | 9.3% | 0 |
| middle | Silent | 184 | 20 | 0 | 0 (0.0%) | 0/1000 | — | 0.255 | 8.4% | 0 |
| repeat | Ironclad | 373 | 98 | 3 | 0 (0.0%) | 0/1000 | — | 0.220 | 8.2% | 0 |
| repeat | Silent | 196 | 34 | 0 | 0 (0.0%) | 0/1000 | — | 0.257 | 8.5% | 0 |
| broad | Ironclad | 359 | 104 | 4 | 0 (0.0%) | 0/1000 | — | 0.217 | 9.1% | 0 |
| broad | Silent | 195 | 29 | 1 | 0 (0.0%) | 0/1000 | — | 0.258 | 8.3% | 0 |
| dense | Ironclad | 361 | 108 | 0 | 0 (0.0%) | 0/1000 | — | 0.213 | 9.5% | 0 |
| dense | Silent | 204 | 38 | 0 | 0 (0.0%) | 0/1000 | — | 0.247 | 9.4% | 0 |
| full | Ironclad | 374 | 109 | 4 | 0 (0.0%) | 0/1000 | — | 0.213 | 9.3% | 0 |
| full | Silent | 224 | 35 | 0 | 0 (0.0%) | 0/1000 | — | 0.243 | 9.2% | 0 |
| off | Ironclad | 351 | 86 | 5 | 0 (0.0%) | 0/1000 | — | 0.209 | 8.7% | 0 |
| off | Silent | 234 | 40 | 0 | 0 (0.0%) | 0/1000 | — | 0.243 | 9.3% | 0 |
| boost | Ironclad | 365 | 105 | 5 | 0 (0.0%) | 0/1000 | — | 0.212 | 8.8% | 0 |
| boost | Silent | 224 | 45 | 0 | 0 (0.0%) | 0/1000 | — | 0.241 | 9.2% | 0 |
| net | Ironclad | 4 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.113 | 8.4% | 0 |
| net | Silent | 1 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.136 | 7.5% | 0 |
| search | Ironclad | 360 | 102 | 2 | 0 (0.0%) | 0/1000 | — | 0.211 | 8.7% | 0 |
| search | Silent | 199 | 33 | 0 | 0 (0.0%) | 0/1000 | — | 0.241 | 9.8% | 0 |

## Drafts

| Card | Community | binary | dense | full |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 35.6% (63/177) | 57.2% (123/215) | 56.2% (118/210) |
| Juggling | 11.1% | 20.0% (37/185) | 17.6% (38/216) | 13.8% (28/203) |
| Stoke | 49.7% | 5.0% (1/20) | 36.1% (13/36) | 14.7% (5/34) |
| Thrash | 39.7% | 9.5% (2/21) | 27.0% (10/37) | 20.9% (9/43) |
| Acrobatics | 45.0% | 37.5% (63/168) | 52.3% (90/172) | 52.5% (93/177) |
| Adrenaline | 76.0% | 25.0% (3/12) | 56.2% (9/16) | 50.0% (6/12) |
| Corrosive Wave | 13.0% | 43.5% (10/23) | 47.4% (9/19) | 52.4% (11/21) |
| Envenom | 28.1% | 60.0% (6/10) | 38.9% (7/18) | 50.0% (7/14) |
| Grand Finale | 3.7% | 11.1% (1/9) | 21.4% (3/14) | 33.3% (5/15) |
| Master Planner | 15.2% | 33.3% (4/12) | 0.0% (0/13) | 9.1% (1/11) |
| Prepared | 37.7% | 30.7% (132/430) | 50.9% (231/454) | 51.2% (237/463) |

Cells show picks per offer. The [community panel](spirejoy/results/graph15.json) is a descriptive comparison. Routes, survival, rare offers and simulator version differences limit comparisons.

## What the policy learned

[Checkpoint evaluation](spirejoy/results/graph88-stages.json) shows first-boss clears increasing from 56 to 82 for Ironclad and 18 to 29 for Silent after joy-only pretraining. All checkpoints use the same public search and directed graph. Removing search from Full reduced first-boss clears to zero. Keeping search and removing neural combat scores preserved 102 and 33 clears. The neural policy still depends heavily on search.

Disabling the graph changed the top choice on 59 of 256 held-out reward menus. The graph can rerank cards, but its design preserves the probability of skipping on a given menu. On [251 separate Act 2 menus](spirejoy/results/graph88-late.json) the average skip probability barely differed between positions where both sampled continuations favored skipping and those where both favored taking a card.

Full converted discard refunds into damage or absorbed block in 46 of 1,000 Silent runs, compared with 29 under the win-only control. It took Master Planner once in 11 offers, with no verified downstream enchantment activation. Ironclad showed a damaging redraw after compressing to at most eight active cards in just one of 394 boss fights.

## Reproduction

See [setup and commands](spirejoy/GRAPH88.md#reproduction). The local archive contains offline models and an Apple Silicon runner. The game advisor remains unchanged.
