# SpireJoy · Scratch 90

**The two-stage Full policy cleared the first boss in 88 of 1,000 Ironclad runs and 36 of 1,000 Silent runs.** The win-only control with matched inference cleared it 49 and 17 times. Full recorded 0 complete wins across 2,000 starts. The share of highlight wins among wins is undefined. This is an offline research model.

[Study plan](spirejoy/GRAPH90_PLAN.md) · [Detailed report](spirejoy/GRAPH90.md) · [Paired results](spirejoy/results/graph90.json) · [Search audit](spirejoy/results/graph90-transfer.json) · [Knowledge graph](spirejoy/results/graph90-conflict.json)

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
       total take & skip    card scores + g      scores + search offset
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

          Stage 2
          Build   [A] [B] [C] [Skip]   four continuations per option
                  all actions  → paired return differences in PPO
                  cards only   → conditional ranking loss
                  two menus    → order skip odds by relative returns

          Combat  [X] [Y] [End turn]   all legal alternatives at sampled roots
                  battle result → pairwise combat loss
                  cleared fights with search → detached target distribution
                  combat without search      → match targets on the same inputs
                  only Block 2C, its RMSNorm and combat head train in this step
~~~


The policy shares 209,810 trainable parameters across Ironclad and Silent. The first Transformer block reads public observations. The second block and scoring head specialize in combat or deck building. Graph scores adjust the conditional distribution over offered cards while preserving each menu's skip probability. Combat search evaluates candidate actions in three sampled worlds. Both the graph and search are available in the win-only control.

## Training

All weights originate from the same random initialization. Full resumes a verified scratch checkpoint and its Adam state after 64 joy-only batches. The independent [JoyRM](spirejoy/joyrm/settled30.py) computes a terminal score even for lost runs. It averages battle-level burst, effective links, useful draw and reuse. W denotes a full clear.

$$
J=\operatorname{mean}_b(0.35B_b+0.30L_b+0.20F_b+0.15E_b),\qquad R_1=J/2,\qquad R_2=(W+J)/2.
$$

In the second 64 batches, both towers train jointly with clipped PPO and paired continuations for legal choices. Card ranking uses three held continuation streams per option. Battle ranking uses win differences in the current fight. Full also compares pairs of draft menus where stopping has opposite estimated advantages.

$$
L_{\rm main}=L_{\rm joint}+0.08L_{\rm cards}+0.03L_{\rm fight}+0.06L_{\rm order}.
$$

After each joint batch, the combat block and head take 12 additional steps to match the policy's own search-assisted action distributions from cleared battles. The shared block and build tower stay fixed for these steps. The fraction of paired roots that play an entire suffix without search rises from one eighth to one half. Training excludes external checkpoints, human decisions, named-card incentives, and rewards for HP, deck size, skipping or graph agreement.

## Combat search

The search estimates the rest of the turn and up to four future turns in three blinded worlds. Full compresses each score gap d to the rounded value of 120d/(120+d), capped at 108. Long caps d at 108 directly. Both average the penalties across worlds and apply the relative differences to the combat logits. Search affects action sampling and the PPO probability calculation. The terminal reward is identical in both runs.

## A10 results

Each row covers the same 1,000 openings per character. **Matched** and **Binary** share the win-only checkpoint. Matched uses Full's inference settings. Binary uses short search. Base stops after stage one. Net disables Full's combat search. Search keeps Full's build tower and zeroes the combat logits before adding search. Off removes the graph, Boost quadruples its weight. A highlight win requires W = 1 and J ≥ 0.70. A dash means there were no wins to rate. One Ironclad run in Long reached the turn limit and remains in the denominator. J is a rule proxy, with no human evaluations on these starts.

| Policy | Hero | Boss 1 reached | Act 1 clear | Act 2 clear | Wins | Highlight wins | Among wins | Mean J | Skip | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 224 | 47 | 0 | 0 (0.0%) | 0/1000 | — | 0.179 | 23.7% | 0 |
| binary | Silent | 143 | 16 | 0 | 0 (0.0%) | 0/1000 | — | 0.200 | 24.2% | 0 |
| matched | Ironclad | 238 | 49 | 3 | 0 (0.0%) | 0/1000 | — | 0.178 | 24.2% | 0 |
| matched | Silent | 143 | 17 | 0 | 0 (0.0%) | 0/1000 | — | 0.199 | 25.2% | 0 |
| base | Ironclad | 302 | 76 | 2 | 0 (0.0%) | 0/1000 | — | 0.203 | 9.9% | 0 |
| base | Silent | 174 | 30 | 0 | 0 (0.0%) | 0/1000 | — | 0.232 | 10.0% | 0 |
| long | Ironclad | 343 | 99 | 3 | 0 (0.0%) | 0/1000 | — | 0.212 | 7.4% | 1 |
| long | Silent | 213 | 52 | 0 | 0 (0.0%) | 0/1000 | — | 0.248 | 5.3% | 0 |
| full | Ironclad | 318 | 88 | 4 | 0 (0.0%) | 0/1000 | — | 0.206 | 15.0% | 0 |
| full | Silent | 187 | 36 | 1 | 0 (0.0%) | 0/1000 | — | 0.236 | 8.7% | 0 |
| net | Ironclad | 6 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.139 | 14.5% | 0 |
| net | Silent | 3 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.156 | 8.0% | 0 |
| search | Ironclad | 304 | 67 | 3 | 0 (0.0%) | 0/1000 | — | 0.202 | 15.2% | 0 |
| search | Silent | 179 | 23 | 0 | 0 (0.0%) | 0/1000 | — | 0.238 | 9.5% | 0 |
| off | Ironclad | 298 | 72 | 1 | 0 (0.0%) | 0/1000 | — | 0.205 | 15.0% | 0 |
| off | Silent | 180 | 23 | 1 | 0 (0.0%) | 0/1000 | — | 0.237 | 8.7% | 0 |
| boost | Ironclad | 324 | 88 | 3 | 0 (0.0%) | 0/1000 | — | 0.206 | 15.0% | 0 |
| boost | Silent | 179 | 34 | 1 | 0 (0.0%) | 0/1000 | — | 0.235 | 8.9% | 0 |

### Reward-card picks

These [community totals](spirejoy/results/graph15.json) are a descriptive comparison. Training has no access to the table. Rates condition on the offer, so a different policy can face a different set of opportunities.

| Card | Community | matched | long | full |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 37.4% (73/195) | 55.3% (121/219) | 67.5% (135/200) |
| Juggling | 11.1% | 25.9% (44/170) | 25.9% (51/197) | 14.7% (28/191) |
| Stoke | 49.7% | 33.3% (5/15) | 19.4% (6/31) | 19.0% (4/21) |
| Thrash | 39.7% | 15.0% (3/20) | 28.1% (9/32) | 11.1% (3/27) |
| Acrobatics | 45.0% | 38.3% (67/175) | 48.7% (96/197) | 57.6% (102/177) |
| Adrenaline | 76.0% | 20.0% (2/10) | 25.0% (3/12) | 45.5% (5/11) |
| Corrosive Wave | 13.0% | 35.7% (5/14) | 70.6% (12/17) | 72.2% (13/18) |
| Envenom | 28.1% | 47.1% (8/17) | 50.0% (11/22) | 36.8% (7/19) |
| Grand Finale | 3.7% | 8.3% (1/12) | 14.8% (4/27) | 26.3% (5/19) |
| Master Planner | 15.2% | 30.0% (3/10) | 31.8% (7/22) | 33.3% (5/15) |
| Prepared | 37.7% | 33.9% (156/460) | 55.1% (291/528) | 56.3% (267/474) |

## Evidence

- **Learning without search.** On [512 fixed boss starts](spirejoy/results/graph90-exam.json), Full cleared 238, the same network without search cleared 29, and search without neural combat logits cleared 245. Boss starts are a separate diagnostic.
- **Delayed setup.** The [same 37 opportunities](spirejoy/results/graph90-transfer.json) gave Master Planner mean play probability 26.3% under the raw Full network and 3.2% with search. The 37 positions came from three runs. On [forced replays](spirejoy/results/graph90-links.json) with a fixed reference continuation, only two of 39 branches had a traceable activation.
- **Drafting.** Removing the graph switched 82 of 320 first choices. Quadrupling it switched 6 relative to default. In held Act 2 states, Full's skip probability ranked decisions favoring a skip above decisions favoring a take in 41.7% of Ironclad comparisons and 59.6% of Silent comparisons.
- **Training signal.** Only 7 of 639 draft forks in stage two showed any difference in empirical full-run win rate across legal options. [Training audit](spirejoy/results/graph90-credit.json) uses repeated continuations. One random initialization limits generalization.

## Reproduction

See [setup and commands](spirejoy/GRAPH90.md#reproduction). The offline bundle targets Apple Silicon. The installed advisor remains unchanged.
