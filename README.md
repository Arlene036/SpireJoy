# SpireJoy · A graph-guided policy for deck building and combat

A shared Transformer chooses actions for Ironclad and Silent. A directed graph guides card rewards. An independent rule model scores the completed run from combat events. Only simulator trajectories enter PPO. Human footage and authored relations inform the design. Human moves and community pick rates supply no training labels.

[Experiment report](spirejoy/GRAPH3.md) · [Measured results](spirejoy/results/graph3.json) · [Knowledge graph](spirejoy/knowledge/README.md) · [Scoring rules](spirejoy/JOYRM16.md) · [PPO](spirejoy/kg_scale.py) · [Fixed-state checks](spirejoy/kg_monitor.py)

## Results

**The 3R policy won 72/96 starts (75.0%).** Pulse flagged 23/72 wins (31.9%) or 23/96 starts (24.0%). The matched no-graph fit won 73/96 with 22 highlights. The difference in highlights per start was +1.04 percentage points, with a paired 95% bootstrap interval from −8.33 to +10.42 points. The target of over 70% of wins remains unmet. This is a research candidate.

The graph changed 217 of 2,050 local draft choices without overriding a skip. Disabling it for entire runs with the same 3R weights produced 70 wins and 18 highlights. Average build realization among winners increased from 0.194 to 0.235 on Ironclad and from 0.248 to 0.276 on Silent relative to the unguided fit. Winning decks were still larger at 36.1 and 36.5 cards. Silent never took Master Planner or Corrosive Wave in these evaluations.

The table uses the graph setting during training on the left of each arrow and at evaluation on the right. Zero turns the graph off. 1 and 2 add graph support to the logits. 3R applies weight 3 within the card options and leaves the local take or skip decision to the network. Both the strength and normalization change between 2 and 3R.

Each cell uses the same 48 A10 starts per character, drawn evenly from two previously used development panels. Each fit uses a separate set of 64 simulated runs. The unmodified checkpoint and a cached win-only policy provide context. The matched 0 → 0 fit isolates the effect of adding graph guidance under the same terminal objective. [Pulse](spirejoy/pulse_reward.py) flags wins above a fixed score threshold. It shares event inputs with JoyRM. Human enjoyment and learning transfer remain unmeasured.

| Role | Train → play | Wins / starts | Highlights / wins | Highlights / starts |
| --- | --- | --- | --- | --- |
| Ironclad | Win reference | 34/48 (70.8%) | 7/34 (20.6%) | 7/48 (14.6%) |
| Ironclad | Start | 33/48 (68.8%) | 9/33 (27.3%) | 9/48 (18.8%) |
| Ironclad | 0 → 0 | 37/48 (77.1%) | 13/37 (35.1%) | 13/48 (27.1%) |
| Ironclad | 0 → 1 | 37/48 (77.1%) | 11/37 (29.7%) | 11/48 (22.9%) |
| Ironclad | 1 → 0 | 30/48 (62.5%) | 9/30 (30.0%) | 9/48 (18.8%) |
| Ironclad | 1 → 1 | 35/48 (72.9%) | 8/35 (22.9%) | 8/48 (16.7%) |
| Ironclad | 0 → 2 | 36/48 (75.0%) | 13/36 (36.1%) | 13/48 (27.1%) |
| Ironclad | 2 → 0 | 34/48 (70.8%) | 13/34 (38.2%) | 13/48 (27.1%) |
| Ironclad | 2 → 2 | 37/48 (77.1%) | 16/37 (43.2%) | 16/48 (33.3%) |
| Ironclad | 0 → 3R | 38/48 (79.2%) | 10/38 (26.3%) | 10/48 (20.8%) |
| Ironclad | 3R → 0 | 33/48 (68.8%) | 8/33 (24.2%) | 8/48 (16.7%) |
| Ironclad | 3R → 3R | 35/48 (72.9%) | 13/35 (37.1%) | 13/48 (27.1%) |
| Silent | Win reference | 36/48 (75.0%) | 8/36 (22.2%) | 8/48 (16.7%) |
| Silent | Start | 37/48 (77.1%) | 7/37 (18.9%) | 7/48 (14.6%) |
| Silent | 0 → 0 | 36/48 (75.0%) | 9/36 (25.0%) | 9/48 (18.8%) |
| Silent | 0 → 1 | 34/48 (70.8%) | 7/34 (20.6%) | 7/48 (14.6%) |
| Silent | 1 → 0 | 35/48 (72.9%) | 7/35 (20.0%) | 7/48 (14.6%) |
| Silent | 1 → 1 | 34/48 (70.8%) | 2/34 (5.9%) | 2/48 (4.2%) |
| Silent | 0 → 2 | 33/48 (68.8%) | 5/33 (15.2%) | 5/48 (10.4%) |
| Silent | 2 → 0 | 34/48 (70.8%) | 8/34 (23.5%) | 8/48 (16.7%) |
| Silent | 2 → 2 | 30/48 (62.5%) | 4/30 (13.3%) | 4/48 (8.3%) |
| Silent | 0 → 3R | 36/48 (75.0%) | 11/36 (30.6%) | 11/48 (22.9%) |
| Silent | 3R → 0 | 37/48 (77.1%) | 10/37 (27.0%) | 10/48 (20.8%) |
| Silent | 3R → 3R | 37/48 (77.1%) | 10/37 (27.0%) | 10/48 (20.8%) |
| Total | Win reference | 70/96 (72.9%) | 15/70 (21.4%) | 15/96 (15.6%) |
| Total | Start | 70/96 (72.9%) | 16/70 (22.9%) | 16/96 (16.7%) |
| Total | 0 → 0 | 73/96 (76.0%) | 22/73 (30.1%) | 22/96 (22.9%) |
| Total | 0 → 1 | 71/96 (74.0%) | 18/71 (25.4%) | 18/96 (18.8%) |
| Total | 1 → 0 | 65/96 (67.7%) | 16/65 (24.6%) | 16/96 (16.7%) |
| Total | 1 → 1 | 69/96 (71.9%) | 10/69 (14.5%) | 10/96 (10.4%) |
| Total | 0 → 2 | 69/96 (71.9%) | 18/69 (26.1%) | 18/96 (18.8%) |
| Total | 2 → 0 | 68/96 (70.8%) | 21/68 (30.9%) | 21/96 (21.9%) |
| Total | 2 → 2 | 67/96 (69.8%) | 20/67 (29.9%) | 20/96 (20.8%) |
| Total | 0 → 3R | 74/96 (77.1%) | 21/74 (28.4%) | 21/96 (21.9%) |
| Total | 3R → 0 | 70/96 (72.9%) | 18/70 (25.7%) | 18/96 (18.8%) |
| Total | 3R → 3R | 72/96 (75.0%) | 23/72 (31.9%) | 23/96 (24.0%) |

## Architecture

Each bracket in the policy input represents one token. The two towers share three frozen self-attention blocks. The final blocks and heads are trained jointly. The graph changes the distribution on legal draft actions only.

```text
MODEL 1   PUBLIC TOKENS    one bracket = one token

Build    [run] [boss] [deck A ×2] [deck B+] [relic] [potion] [map] ...
         [offer A] [offer B+] [offer C] [skip]
Combat   [run] [player] [enemy] [power] [hand A] [hand B] [pile C] ...
         [play A → enemy] [play B] [end turn]

                  ID, category and section embeddings
                      + numeric features per token
               (210 fields + 48 prior slots → 512 → SiLU → 256)
                                   │
                       [x₀] [x₁] ... [xₙ]      width 256
                                   │
             ┌────── Frozen shared Transformer × 3 ───────┐
             │ U = RMSNorm(X)                             │
             │ Q = U Wq          K = U Wk       V = U Wv  │
             │ Y = X + SelfAttention(Q,K,V)   4 × 64      │
             │ Z = Y + SwiGLU(RMSNorm(Y))  256 → 704 → 256│
             └─────────────────────┬──────────────────────┘
                            Decision type
                    ┌──────────────┴──────────────┐
               BUILD TOWER                    COMBAT TOWER
        Trainable block 4B + norm         Trainable block 4C + norm
            [option] [state]                [option] [state]
                   + [kind]                        + [kind]
                     │                               │
               Trainable fusion                Trainable fusion
                 SiLU → 256                      SiLU → 256
              ┌──────┴────────┐                      │
         Card rewards   Other build                Combat
           w_draft        w_build                 w_combat
           256 → 1        256 → 1                 256 → 1
              │               │                      │
              └───────────────┴──────────────────────┘
              One scalar per legal option in the active head
                                   │
 DIRECTED GRAPH                    │
 [held cards in observed order]    │
 [neighbors] [gaps] [options]      │
          │                        │
    support K per offer ───────► Draft policy only
                      0   · raw option scores
                    1,2   · add λK to each card
                     3R   · keep take / skip, rerank cards
                                   │
                Train · sample        Test · greedy
                                   │
                 Simulated actions and outcomes

        MODEL 2    JoyRM 16 · independent terminal evaluator

        [final deck] [boss 1 events] [boss 2 events] [instance IDs]
                 [draw / spend / discard / hit / block / burn]
         [resource caller] [card instance] [power] [relic slot]
                                   │
                      Resource paths + damage ledger
                 ┌─────────────────┴──────────────────┐
         P   output share, active turns,      S   strength, burst,
             recurring links, overlap             exhaust, discard,
         C   resources turned into outcomes       poison, shivs
         E   productive returns                       │
                 └─────────────────┬──────────────────┘
            J = min(1, .50 P + .25 C + .25 E + .15 max(S))
                                   │
               [terminal win W]  →  R = W (.10 + .90 J²)
                                   │
                    one payment per completed game
                                   │
             PPO with clipping and KL on both trainable towers
          No gradients through the graph or the terminal evaluator
```

### Graph guidance

The [graph compiler](spirejoy/kg_build.py) maps 183 public entity names from the v0.115.0 graph to the v0.111.0 simulation vocabulary. Matching names do not guarantee matching effects. The adapter uses directed group membership and acquisition order. It ignores the website's per-card weights. A source contributes $w/(1+n)$ to a candidate in a related group with $n$ copies already owned. The earliest distinct source still present has weight 1, the latest other source 0.95, and the rest 0.65. Multiple contributions combine as one minus the product of their complements. Skip and unknown options receive zero support.

For 3R, the network assigns the total probability of taking a card. Within the card set $A$, the conditional policy uses the graph prior $K$. The implementation differentiates through the normalization.

$$
\pi_{3R}(i|s)=\pi_0(A|s)\frac{\exp((z_i+3K_i)/T)}{\sum_{a\in A}\exp((z_a+3K_a)/T)}.
$$

Greedy evaluation preserves the network's original skip decision. Later menus and the learned weights may still change. The policy can adapt its build without following every link. Relics enter the network and the terminal event ledger. The graph currently has card sources only.

### Objective and optimization

The [standalone evaluator](spirejoy/joyrm/joy16.py) sees the final deck and the two final boss fights. It receives no graph scores. $P$ combines attributed output, sustained activity, repeated collaboration and recurrence across fights. $C$ measures resource conversion and $E$ measures productive reuse. $S$ covers strength, burst, exhaust cycles, discard cycles, poison and shivs.

$$
\begin{aligned}
P &= .30\,Output+.25\,Engine+.25\,Synergy+.20\,Realization \\
J &= \min(1,.50P+.25C+.25E+.15\max S) \\
R &= W(.10+.90J^2).
\end{aligned}
$$

Only a win pays out. There is no independent payment for any card, the graph, deck size, skipping, or remaining health. Each arm uses three full-batch Adam steps with clipped PPO and an old-to-new KL penalty. There are 1,184 draft, 768 other build and 1,536 combat decisions per fit. The behavior temperature is 1.5 for drafting and 1 otherwise. Sampling and policy recomputation use the same graph intervention.

## Does the network retain graph knowledge?

The following measurements switch guidance off at every PPO step and use the same 941 menus. The step columns show expected graph support conditional on selecting one of the cards, restricted to menus with unequal support. Preferred includes ties among cards. Skipped covers all menus. Context pp measures whether two matched states favor different cards in the expected direction. Both matched requires the correct reversal in both states. These diagnostic states can differ in other ways.

| Role | Train | Start | Step 1 | Step 2 | Step 3 | Preferred | Skipped | Context pp | Both matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 0 | 0.45919 | 0.45789 | 0.45808 | 0.45854 | 128/362 (35.4%) | 78/482 (16.2%) | -0.37 | 7/228 (3.1%) |
| Ironclad | 1 | 0.45919 | 0.45852 | 0.45827 | 0.45846 | 131/362 (36.2%) | 59/482 (12.2%) | -0.29 | 9/228 (3.9%) |
| Ironclad | 2 | 0.45919 | 0.46020 | 0.46011 | 0.45950 | 132/362 (36.5%) | 65/482 (13.5%) | -0.43 | 7/228 (3.1%) |
| Ironclad | 3 | 0.45919 | 0.45900 | 0.45850 | 0.45811 | 128/362 (35.4%) | 66/482 (13.7%) | -0.08 | 9/228 (3.9%) |
| Silent | 0 | 0.39925 | 0.39983 | 0.40015 | 0.40051 | 96/311 (30.9%) | 91/459 (19.8%) | +1.61 | 6/197 (3.0%) |
| Silent | 1 | 0.39925 | 0.39955 | 0.39947 | 0.39933 | 95/311 (30.5%) | 82/459 (17.9%) | +1.51 | 5/197 (2.5%) |
| Silent | 2 | 0.39925 | 0.39906 | 0.39920 | 0.39945 | 96/311 (30.9%) | 81/459 (17.6%) | +1.55 | 6/197 (3.0%) |
| Silent | 3 | 0.39925 | 0.39871 | 0.39822 | 0.39768 | 95/311 (30.5%) | 84/459 (18.3%) | +1.46 | 6/197 (3.0%) |

Only 46/941 raw choices differ between 3R and the matched unguided fit. Nine move toward higher graph support and ten toward lower support. Conditional alignment changes little. Graph use during sampling is measurable. Retained context sensitivity remains unproven.

## Pick rates outside shops

Community figures cover [30,624 Ironclad and 25,772 Silent A10 solo runs](spirejoy/V8_FORK_RESULTS.md). Denominators count menus containing the card. Routes, survival and game versions affect exposure.

| Card | Community | Win reference | 0 → 0 | 1 → 0 | 1 → 1 | 2 → 0 | 2 → 2 | 3R → 0 | 3R → 3R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 2/26 (7.7%) | 4/28 (14.3%) | 1/27 (3.7%) | 2/28 (7.1%) | 2/28 (7.1%) | 5/27 (18.5%) | 1/29 (3.4%) | 3/25 (12.0%) |
| Thrash | 2213/5572 (39.7%) | 1/11 (9.1%) | 0/14 (0.0%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/11 (0.0%) | 1/10 (10.0%) | 0/12 (0.0%) | 1/10 (10.0%) |
| Stoke | 2782/5602 (49.7%) | 10/12 (83.3%) | 12/15 (80.0%) | 12/14 (85.7%) | 14/17 (82.4%) | 15/18 (83.3%) | 14/18 (77.8%) | 12/14 (85.7%) | 14/19 (73.7%) |
| Bloodletting | 7557/13184 (57.3%) | 0/20 (0.0%) | 4/22 (18.2%) | 4/23 (17.4%) | 7/23 (30.4%) | 4/24 (16.7%) | 9/24 (37.5%) | 4/22 (18.2%) | 6/24 (25.0%) |
| Master Planner | 736/4847 (15.2%) | 0/17 (0.0%) | 0/17 (0.0%) | 0/17 (0.0%) | 0/16 (0.0%) | 0/15 (0.0%) | 0/13 (0.0%) | 0/17 (0.0%) | 0/14 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/15 (0.0%) | 0/16 (0.0%) | 0/18 (0.0%) | 0/18 (0.0%) | 0/18 (0.0%) | 0/18 (0.0%) | 0/17 (0.0%) | 0/19 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/10 (0.0%) | 0/11 (0.0%) | 0/11 (0.0%) | 0/11 (0.0%) | 0/13 (0.0%) | 0/9 (0.0%) | 0/12 (0.0%) | 0/10 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 12/14 (85.7%) | 12/13 (92.3%) | 15/16 (93.8%) | 14/15 (93.3%) | 12/13 (92.3%) | 13/14 (92.9%) | 13/14 (92.9%) | 14/14 (100.0%) |
| Acrobatics | 4977/11060 (45.0%) | 9/25 (36.0%) | 11/26 (42.3%) | 14/28 (50.0%) | 12/27 (44.4%) | 13/26 (50.0%) | 12/26 (46.2%) | 12/26 (46.2%) | 11/26 (42.3%) |
| Prepared | 12205/32390 (37.7%) | 32/77 (41.6%) | 33/74 (44.6%) | 33/76 (43.4%) | 33/76 (43.4%) | 28/72 (38.9%) | 31/74 (41.9%) | 28/71 (39.4%) | 32/74 (43.2%) |
| Envenom | 1372/4886 (28.1%) | 3/11 (27.3%) | 6/15 (40.0%) | 4/12 (33.3%) | 4/13 (30.8%) | 4/14 (28.6%) | 5/13 (38.5%) | 3/13 (23.1%) | 3/14 (21.4%) |

## Run locally

The [reproduction guide](spirejoy/GRAPH3.md#how-to-reproduce) lists local simulator and checkpoint dependencies. Repository results contain aggregates. The separate Apple Silicon experiment bundle includes the policies, replay tools, scorer and an offline viewer. No live game assistant was changed. Open `menus.html` or run the following commands in the extracted folder.

```sh
uv run --no-project python kg_play.py Silent 97130000 --policy ranked --scale 3
uv run --no-project python kg_play.py Silent 97130000 --policy ranked --scale 0
```
