# SpireJoy · Scratch 89

**The scratch policy defeated the first boss in 110 of 1,000 Ironclad runs and 40 of 1,000 Silent runs.** The win-only control cleared it 55 and 21 times, respectively. Neither hero won a full run. This is an offline research checkpoint.

[Training plan](spirejoy/GRAPH89_PLAN.md) · [Methods and findings](spirejoy/GRAPH89.md) · [Paired results](spirejoy/results/graph89.json) · [Graph audit](spirejoy/results/graph89-conflict.json)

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

          Stage 2
          Build   [A] [B] [C] [Skip]   four continuations per option
                  all actions  → paired return differences in PPO
                  cards only   → conditional ranking loss
                  two menus    → order skip odds by relative returns (Full)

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

**Model key**

Binary trains on W alone. Base stops after stage one. Dense includes card and combat ranking. Self adds self-distillation. Fade also reduces search during training. Full adds the stopping loss. Off and Boost change only the inference graph weight to zero or four times its default. Net removes combat search from Full. The other models with a net suffix do the same for their named policy. Search zeros out Full's neural combat logits.

## A10 results

Each actor starts on the same 1,000 openings per hero. A highlight win is a full clear with J ≥ 0.70. A dash means the share is undefined. The score is a rule proxy. These runs have no independent human ratings.

| Policy | Hero | Boss 1 reached | Act 1 clear | Act 2 clear | Wins | Highlight wins | Among wins | Mean J | Skip | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 237 | 55 | 1 | 0 (0.0%) | 0/1000 | — | 0.183 | 23.1% | 0 |
| binary | Silent | 139 | 21 | 0 | 0 (0.0%) | 0/1000 | — | 0.201 | 23.5% | 0 |
| base | Ironclad | 296 | 74 | 2 | 0 (0.0%) | 0/1000 | — | 0.200 | 9.8% | 0 |
| base | Silent | 178 | 28 | 0 | 0 (0.0%) | 0/1000 | — | 0.228 | 10.2% | 0 |
| dense | Ironclad | 323 | 96 | 1 | 0 (0.0%) | 0/1000 | — | 0.211 | 9.1% | 0 |
| dense | Silent | 205 | 39 | 0 | 0 (0.0%) | 0/1000 | — | 0.244 | 9.6% | 0 |
| self | Ironclad | 326 | 95 | 2 | 0 (0.0%) | 0/1000 | — | 0.208 | 9.1% | 0 |
| self | Silent | 188 | 27 | 0 | 0 (0.0%) | 0/1000 | — | 0.242 | 9.7% | 0 |
| fade | Ironclad | 313 | 92 | 4 | 0 (0.0%) | 0/1000 | — | 0.208 | 9.6% | 0 |
| fade | Silent | 191 | 34 | 0 | 0 (0.0%) | 0/1000 | — | 0.240 | 10.8% | 0 |
| full | Ironclad | 354 | 110 | 0 | 0 (0.0%) | 0/1000 | — | 0.212 | 8.0% | 0 |
| full | Silent | 179 | 40 | 0 | 0 (0.0%) | 0/1000 | — | 0.245 | 4.4% | 0 |
| off | Ironclad | 358 | 90 | 3 | 0 (0.0%) | 0/1000 | — | 0.211 | 7.4% | 0 |
| off | Silent | 187 | 30 | 0 | 0 (0.0%) | 0/1000 | — | 0.245 | 4.5% | 0 |
| boost | Ironclad | 349 | 110 | 2 | 0 (0.0%) | 0/1000 | — | 0.210 | 7.7% | 0 |
| boost | Silent | 192 | 40 | 0 | 0 (0.0%) | 0/1000 | — | 0.243 | 4.1% | 0 |
| net | Ironclad | 9 | 1 | 0 | 0 (0.0%) | 0/1000 | — | 0.141 | 6.1% | 0 |
| net | Silent | 6 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.160 | 2.9% | 0 |
| dense_net | Ironclad | 2 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.120 | 8.9% | 0 |
| dense_net | Silent | 2 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.135 | 10.3% | 0 |
| self_net | Ironclad | 7 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.135 | 9.5% | 0 |
| self_net | Silent | 1 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.152 | 9.4% | 0 |
| fade_net | Ironclad | 6 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.139 | 9.9% | 0 |
| fade_net | Silent | 4 | 0 | 0 | 0 (0.0%) | 0/1000 | — | 0.153 | 10.9% | 0 |
| search | Ironclad | 353 | 105 | 1 | 0 (0.0%) | 0/1000 | — | 0.212 | 7.9% | 0 |
| search | Silent | 195 | 29 | 0 | 0 (0.0%) | 0/1000 | — | 0.244 | 3.9% | 0 |

### Reward-card picks

Rates use offers as denominators. Community data come from [an existing reference panel](spirejoy/results/graph15.json) and were used only for comparison. Versions and player populations may differ.

| Card | Community | binary | dense | full |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 39.6% (74/187) | 62.4% (116/186) | 56.9% (111/195) |
| Juggling | 11.1% | 25.5% (48/188) | 17.5% (37/211) | 16.3% (34/209) |
| Stoke | 49.7% | 20.0% (5/25) | 24.3% (9/37) | 17.9% (5/28) |
| Thrash | 39.7% | 22.2% (4/18) | 17.6% (6/34) | 16.2% (6/37) |
| Acrobatics | 45.0% | 30.6% (49/160) | 48.3% (85/176) | 49.4% (77/156) |
| Adrenaline | 76.0% | 10.5% (2/19) | 50.0% (9/18) | 40.0% (8/20) |
| Corrosive Wave | 13.0% | 53.8% (7/13) | 57.9% (11/19) | 53.8% (7/13) |
| Envenom | 28.1% | 64.3% (9/14) | 25.0% (4/16) | 43.5% (10/23) |
| Grand Finale | 3.7% | 21.4% (3/14) | 13.3% (2/15) | 21.4% (3/14) |
| Master Planner | 15.2% | 25.0% (4/16) | 12.0% (3/25) | 17.6% (3/17) |
| Prepared | 37.7% | 34.5% (176/510) | 56.0% (297/530) | 58.8% (311/529) |

## Diagnostics

- **Combat transfer.** On [512 matched boss starts](spirejoy/results/graph89-exam.json), the unaided Full policy won 23 fights, compared with 17 for Dense and 32 for Fade. Full won 237 with search. Search alone with the same builds won 241.
- **Build execution.** Silent took Master Planner three times. On 37 subsequent decisions where the card was playable, the mean probability assigned to it fell from 22.7% to 0.8% when the search scores were added. The policy never played it. [Action probabilities](spirejoy/results/graph89-opportunities.json) condition on the same observed hands. They do not measure the outcome of removing search for the whole run.
- **Knowledge graph.** Disabling the graph changed the top choice on 86 of 320 new draft menus. Quadrupling its weight changed another 15 relative to the default. The model may still depend on the graph at inference.
- **Stopping decisions.** On [251 held Act 2 menus](spirejoy/results/graph89-stop.json), the stopping score ranked menus favoring a skip above those favoring a take only about 52% of the time. Only 7 of the 639 training draft forks in Full had different observed clear rates across options. These estimates are from a single training initialization.

## Reproduction

See [setup and commands](spirejoy/GRAPH89.md#reproduction). The offline bundle runs on Apple Silicon. The in-game advisor remains unchanged.
