# SpireJoy · Scratch 91

**An offline two-stage policy for Ironclad and Silent.** It cleared the first boss 93 and 48 times in 1,000 A10 starts per hero. There were no complete wins. No in-game assistant was replaced.

[Study plan](spirejoy/GRAPH91_PLAN.md) · [Detailed report](spirejoy/GRAPH91.md) · [Paired results](spirejoy/results/graph91.json) · [Replay checks](spirejoy/results/graph91-audit.json) · [Graph effects](spirejoy/results/graph91-gap.json)

## Architecture

~~~text
One bracket = one token. Build and Combat are separate decision snapshots.

 BUILD   [State] [Boss] [Map node] [Deck card + count] [Deck card+] [Relic]
         [Potion] [Take A] [Take B+] [Take C] [Skip]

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
        Take mass, skip    Rank cards        Add search offset
              │            + graph bias            │
              │            softmax(T=.35)        softmax
              ╰──────────────┘                     │
            [P(A)] [P(B+)] [P(C)] [P(skip)]     [P(X)] [P(Y)] ...

 EACH BLOCK   U = RMSNorm(X)           Q = UWq    K = UWk    V = UWv
              Y = X + SelfAttention(Q,K,V)         two heads of width 16
              H = Y + SwiGLU(RMSNorm(Y))           32 → 80 → 32
 EACH HEAD    one logit per action, using the option, state and action kind
              score = wᵀ SiLU(Wo h_option + Ws h_state + Wk e_kind + b) + c

 TRAINING     Joint PPO and fork ranking update both towers
              Successful combat distributions → KL on unassisted logits
              KL updates token encoder + block 1 + combat block and head
              Independent terminal JoyRM reads completed battle logs
~~~

The policy shares 209,810 parameters across both heroes. The graph adds a conditional card score from the current deck and the offered cards. The model retains full control over the probability of skipping. Standard combat inference simulates three possible worlds with hidden future draw order, samples four lines per action and extends one line by four turns.

## Training

Both towers originate from a single random initialization. There are no author policy weights, human actions, card preferences, deck size bonuses, skip bonuses or remaining health rewards. Human evidence is for evaluation. The simulator, rule scores, self-generated practice states, search and knowledge graph supply prior information.

[JoyRM](spirejoy/joyrm/settled30.py) is a separate rule model. It averages capped combat scores for effective burst (35%), realized resource links (30%), useful draw (20%) and supported reuse (15%). Failed runs retain this score J. The win bit W measures a complete climb.

1. Pretrain for 64 batches on J/2. Both heroes share a checkpoint and optimizer state.
2. Train for 64 batches on (W+J)/2. Sample legal alternatives from the same state. Combine PPO with fork comparisons, card ranking, combat outcome and relative skip ordering. The local terms compare the current or next fight and resource use among clears. Distill the policy's own successful search distributions into the shared encoder and combat tower.

## A10 results

Every cell is Ironclad / Silent. Counts use 1,000 paired starts per hero. J is a rule proxy over all runs. A highlight win requires a complete win with J at least 0.70. Its rate per start was 0% and its share of wins is undefined.

| Policy | Boss 1 I / S | Boss 2 I / S | Run wins I / S | Mean J, I / S | Skip I / S |
| --- | --- | --- | --- | --- | --- |
| binary | 67 / 31 | 1 / 0 | 0 / 0 | 0.186 / 0.210 | 23.4% / 23.4% |
| full | 93 / 48 | 0 / 1 | 0 / 0 | 0.209 / 0.261 | 17.1% / 14.3% |
| off | 86 / 35 | 0 / 0 | 0 / 0 | 0.210 / 0.258 | 16.7% / 14.2% |
| boost | 100 / 52 | 0 / 1 | 0 / 0 | 0.208 / 0.259 | 17.0% / 14.5% |
| search | 76 / 28 | 3 / 0 | 0 / 0 | 0.208 / 0.253 | 16.2% / 13.7% |
| full_net | 1 / 0 | 0 / 0 | 0 / 0 | 0.148 / 0.190 | 14.4% / 12.7% |
| full_retain | 77 / 44 | 2 / 0 | 0 / 0 | 0.212 / 0.261 | 15.9% / 13.4% |

Full uses the standard graph. Off disables it, boost scales it fourfold, search zeros combat network scores, full_net removes combat search and full_retain delays filtering candidate lines. Binary uses the same initial weights and standard inference with a win-only objective. Its sparse feedback produced only 14 main updates compared with 256 main updates and 768 combat distillation updates for Full.

Only 7 of 639 Full draft menus showed a difference in empirical run win rate between options. All seven were Ironclad menus. For Silent, the win term provided no separation in these paired return estimates.

## Draft behavior

[Community counts](spirejoy/results/graph15.json) are descriptive. [Policy picks](spirejoy/results/graph91-choices.json) count reward menus that offered each card. Population, game version and survival differ across samples.

| Card | Community | Win only | Full | Graph off |
| --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 40.9% (81/198) | 46.1% (95/206) | 39.6% (82/207) |
| Juggling | 11.1% | 23.4% (46/197) | 20.9% (40/191) | 12.9% (25/194) |
| Stoke | 49.7% | 15.0% (3/20) | 13.0% (3/23) | 36.4% (8/22) |
| Thrash | 39.7% | 10.7% (3/28) | 14.3% (5/35) | 23.5% (8/34) |
| Acrobatics | 45.0% | 35.7% (61/171) | 44.1% (82/186) | 28.1% (52/185) |
| Adrenaline | 76.0% | 23.8% (5/21) | 52.0% (13/25) | 72.0% (18/25) |
| Corrosive Wave | 13.0% | 38.5% (5/13) | 63.2% (12/19) | 26.1% (6/23) |
| Envenom | 28.1% | 66.7% (12/18) | 30.4% (7/23) | 5.9% (1/17) |
| Grand Finale | 3.7% | 23.5% (4/17) | 38.9% (7/18) | 43.8% (7/16) |
| Master Planner | 15.2% | 30.8% (4/13) | 16.7% (2/12) | 23.1% (3/13) |
| Prepared | 37.7% | 32.4% (167/516) | 58.4% (307/526) | 60.4% (317/525) |

## Evidence and limitations

- Removing the graph changed 74 of 320 first choices on fixed menus. The graph had little effect on estimated continuation returns in the separate Act 2 sample.
- On [512 fixed boss starts](spirejoy/results/graph91-exam.json), the policy won 247 fights with search, 48 without search and 248 with search alone. These are individual fights from repeated diagnostic positions.
- In [natural play](spirejoy/results/graph91-full-receipts.json), the policy took Master Planner in two runs. It played the card in both. This is insufficient evidence for reliable setup or synergy. Human enjoyment is unmeasured.

## Reproduction

See [setup and commands](spirejoy/GRAPH91.md#reproduction). The offline bundle targets Apple Silicon.
