# SpireJoy · Scratch 117

SpireJoy trains one two-tower Transformer for Ironclad and Silent on A10. A directed knowledge graph adjusts card selection. A separate rule model scores realized play at episode end. All learned weights descend from our own random initialization. Human actions, annotations and community frequencies are excluded from training.

**Research checkpoint.** All 14 configurations recorded zero full victories on 1,000 shared openings per hero. The staged policy clears Act 1 more often than the equal-budget victory-only control. Additional practice on repeated Act 2 battles helps on some selected losses, with no reliable improvement three fights later. The game advisor is unchanged.

[Technical report in Chinese](spirejoy/GRAPH117.md) · [Study plan](spirejoy/GRAPH117_PLAN.md) · [Training audit](spirejoy/results/graph117-training.json) · [Full runs](spirejoy/results/graph117.json) · [Tower swaps](spirejoy/results/graph117-cross.json) · [Drafts](spirejoy/results/graph117-choices.json)

## Architecture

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
              │            softmax(T=.35)        softmax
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

 TRAINING     Paired self-play → joint PPO and legal-action ranking
              Draft forks → card ranking and relative value of stopping
              Online fight wins → teacher T=1.0 → full KL + play-only KL
              Offline self-play → 96 updates per batch, both wins and losses
              Shared block and Combat tower updated in both treatments

               [Same Act 2 start] → 6 sampled continuations, parent frozen
                        │                       │
                Search distributions     Fight clear + observed joy
                        │                       │
                 KL on all 6 trials     Outcome minus other 5 trials
                        │                       │
                  imitate & rescue       Clipped ratio, rescue only
                         ╰──────────┬────────────╯
                               Combat loss

 INDEPENDENT   [Fight 1] ... [Fight N] → burst, links, flow, reuse
 RULE JOYRM    J = mean fight score      K = top 4 cleared per act / 12
               W = full run victory        ↓
 TERMINAL      Batches 1–64       J / 2
 RETURN        Batches 65–152     (W + J) / 2
               Batches 153–200    (W + 0.90 K + 0.10 J) / 2
 EVALUATION    Same W and J across all arms. Joy win = W and J ≥ .70
~~~

The graph adjusts scores only among take actions. It preserves total take probability and the probability of skipping. Its contribution is 1.2 times the gap score plus 0.8 times the supply score at ordinary strength. Unmapped relations have no matching contribution. Graph data target v0.115.0 and simulations use v0.111.0. The probabilities in the diagram describe evaluation. Conditional card temperature is 1 during the first stage. The search ranks legal combat actions using simulated continuations with future deck order hidden.

## Training and reward

The [initialization audit](spirejoy/results/graph103-origin.json) reconstructs all 47 tensors from seed 561216. The first 64 batches mask full victories in the terminal return. [Replay](spirejoy/results/graph115-start.json) verifies that no main episode or fork reached victory at this stage. Adding a victory term from the start would have produced identical returns on those paths. Both runs produced identical parameters and optimizer state. The advantage of having early feedback is measurable. The separate effect of postponing the win term remains unresolved.

The [rule model](spirejoy/joyrm/settled30.py) scores each fight using effective burst damage (35%), linked resources (30%), productive extra draws (20%) and reuse of supported card instances (15%). The components saturate at 60, 3, 4 and 4 respectively. J averages across fights including losses. K takes the top four cleared scores per act, fills missing slots with zero and divides the total by 12. W is a full-run victory. There is no bonus for matching a graph edge, taking a specific card, skipping, a small deck or remaining health. These scores do not measure subjective enjoyment directly.

The [joint optimizer](spirejoy/g117_train.py) uses paired PPO with a clipped ratio, same-state legal-action comparisons, KL control on build actions and auxiliary rankings of draft, combat and stop decisions. Every legal action at each chosen fork gets a rollout. Search imitation uses distributions generated by the policy's own combat search. Both extensions use the same number of optimizer steps and replay the same archived starts. The 380 Act 2 battles yield 2,280 attempts and 50,816 multi-action decisions. Only 87 battles include both successes and failures.

For the [additional offline objective](spirejoy/g117_objective.py), each attempt receives 0.7 times fight victory plus 0.3 times the observed fight score. Its advantage is the difference from the mean of its five siblings. The rescue arm adds the clipped probability-ratio objective with coefficient 2 to the imitation loss, holding the original search offsets fixed. The ratio is clipped to [0.8, 1.2]. Long battles contribute more decisions. The reward model stays fixed.

| Actor | Batches | Joint steps | Online | Offline | Menus | Options | Forks | Wins | Fork wins | Ratio outside |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| imitate | 24 | 48 | 1152 | 2304 | 384 | 1741 | 4627 | 8 | 23 | 14.2% |
| rescue | 24 | 48 | 1152 | 2304 | 384 | 1735 | 4618 | 10 | 20 | 13.6% |

Training wins above include resumed states. All main-trajectory wins in the extensions came from Act 3 restarts. They are excluded from full-run performance.

## Matched A10 evaluations

Each row uses the same 1,000 opening seeds per hero, with no restarts. Act columns count clears. A joy win requires victory and J of at least 0.70. With no victories, the conditional rate is undefined. Exit size includes defeats.

- **binary**, **practice** and **bridge** each train for 128 batches. Binary uses victory only. Practice uses the two stages above. Bridge trains for victory in the first 64 batches and uses the same second stage as practice.
- **parent** is the staged checkpoint at batch 176. **imitate** and **rescue** continue it to 200 batches. Their contrast tests the effect of the sibling objective.
- **_net** disables combat search. **off** and **boost** change the rescue graph coefficient to 0 and 4 at inference. **save_ref** and **saving** lower combat temperature and raise simulated potion cost on imitate and rescue respectively.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 58 | 1 | 0 | 0.0% | 0.0% | — | 0.1843 | 16.7 | 0 |
| binary | Silent | 31 | 3 | 0 | 0.0% | 0.0% | — | 0.2033 | 17.9 | 0 |
| practice | Ironclad | 115 | 3 | 0 | 0.0% | 0.0% | — | 0.2215 | 18.6 | 0 |
| practice | Silent | 57 | 2 | 0 | 0.0% | 0.0% | — | 0.2651 | 19.6 | 0 |
| bridge | Ironclad | 97 | 2 | 0 | 0.0% | 0.0% | — | 0.1985 | 17.3 | 0 |
| bridge | Silent | 41 | 0 | 0 | 0.0% | 0.0% | — | 0.2227 | 18.3 | 0 |
| parent | Ironclad | 214 | 7 | 0 | 0.0% | 0.0% | — | 0.2329 | 20.1 | 0 |
| parent | Silent | 121 | 1 | 0 | 0.0% | 0.0% | — | 0.2714 | 20.5 | 0 |
| imitate | Ironclad | 197 | 12 | 0 | 0.0% | 0.0% | — | 0.2314 | 20.1 | 0 |
| imitate | Silent | 110 | 1 | 0 | 0.0% | 0.0% | — | 0.2717 | 20.5 | 0 |
| rescue | Ironclad | 203 | 9 | 0 | 0.0% | 0.0% | — | 0.2302 | 20.0 | 0 |
| rescue | Silent | 96 | 0 | 0 | 0.0% | 0.0% | — | 0.2746 | 20.4 | 0 |
| imitate_net | Ironclad | 39 | 0 | 0 | 0.0% | 0.0% | — | 0.1890 | 17.4 | 0 |
| imitate_net | Silent | 5 | 0 | 0 | 0.0% | 0.0% | — | 0.2220 | 18.5 | 0 |
| rescue_net | Ironclad | 30 | 0 | 0 | 0.0% | 0.0% | — | 0.1874 | 17.4 | 0 |
| rescue_net | Silent | 14 | 0 | 0 | 0.0% | 0.0% | — | 0.2251 | 18.6 | 0 |
| off | Ironclad | 183 | 6 | 0 | 0.0% | 0.0% | — | 0.2266 | 19.8 | 0 |
| off | Silent | 91 | 0 | 0 | 0.0% | 0.0% | — | 0.2693 | 20.4 | 0 |
| boost | Ironclad | 194 | 9 | 0 | 0.0% | 0.0% | — | 0.2274 | 19.9 | 0 |
| boost | Silent | 108 | 1 | 0 | 0.0% | 0.0% | — | 0.2708 | 20.4 | 0 |
| save_ref | Ironclad | 235 | 4 | 0 | 0.0% | 0.0% | — | 0.2383 | 20.5 | 0 |
| save_ref | Silent | 131 | 3 | 0 | 0.0% | 0.0% | — | 0.2793 | 20.8 | 0 |
| saving | Ironclad | 256 | 12 | 0 | 0.0% | 0.0% | — | 0.2415 | 20.6 | 0 |
| saving | Silent | 139 | 2 | 0 | 0.0% | 0.0% | — | 0.2831 | 21.0 | 0 |

All intervals below are exploratory 95% paired bootstrap intervals across openings with 3,000 resamples. They exclude variation across training seeds. Repeated arms share openings. No correction for multiple testing was applied.

| Contrast | Hero | Act 1 pp | Act 2 pp | J × 100 |
| --- | --- | --- | --- | --- |
| practice-binary | Ironclad | +5.70 [+3.50, +8.00] | +0.20 [-0.20, +0.60] | +3.72 [+3.18, +4.27] |
| practice-binary | Silent | +2.60 [+0.90, +4.40] | -0.10 [-0.60, +0.30] | +6.17 [+5.54, +6.82] |
| practice-bridge | Ironclad | +1.80 [-0.70, +4.30] | +0.10 [-0.30, +0.60] | +2.30 [+1.72, +2.90] |
| practice-bridge | Silent | +1.60 [-0.10, +3.40] | +0.20 [+0.00, +0.50] | +4.24 [+3.58, +4.87] |
| imitate-parent | Ironclad | -1.70 [-4.60, +1.40] | +0.50 [-0.30, +1.40] | -0.16 [-0.70, +0.40] |
| imitate-parent | Silent | -1.10 [-3.50, +1.30] | +0.00 [-0.30, +0.30] | +0.02 [-0.56, +0.61] |
| rescue-parent | Ironclad | -1.10 [-4.30, +1.90] | +0.20 [-0.60, +1.00] | -0.28 [-0.84, +0.27] |
| rescue-parent | Silent | -2.50 [-4.90, -0.30] | -0.10 [-0.30, +0.00] | +0.31 [-0.24, +0.87] |
| rescue-imitate | Ironclad | +0.60 [-2.20, +3.40] | -0.30 [-1.10, +0.50] | -0.12 [-0.65, +0.38] |
| rescue-imitate | Silent | -1.40 [-3.70, +0.90] | -0.10 [-0.30, +0.00] | +0.29 [-0.24, +0.81] |
| rescue_net-imitate_net | Ironclad | -0.90 [-2.30, +0.50] | +0.00 [+0.00, +0.00] | -0.16 [-0.61, +0.26] |
| rescue_net-imitate_net | Silent | +0.90 [+0.10, +1.70] | +0.00 [+0.00, +0.00] | +0.31 [-0.20, +0.80] |
| rescue-rescue_net | Ironclad | +17.30 [+14.70, +19.80] | +0.90 [+0.40, +1.50] | +4.28 [+3.70, +4.82] |
| rescue-rescue_net | Silent | +8.20 [+6.30, +10.00] | +0.00 [+0.00, +0.00] | +4.95 [+4.36, +5.55] |
| saving-save_ref | Ironclad | +2.10 [-0.80, +5.10] | +0.80 [+0.10, +1.60] | +0.32 [-0.20, +0.86] |
| saving-save_ref | Silent | +0.80 [-1.60, +3.30] | -0.10 [-0.50, +0.30] | +0.38 [-0.13, +0.90] |
| saving-rescue | Ironclad | +5.30 [+2.30, +8.40] | +0.30 [-0.60, +1.20] | +1.13 [+0.58, +1.68] |
| saving-rescue | Silent | +4.30 [+1.90, +6.80] | +0.20 [+0.00, +0.50] | +0.85 [+0.23, +1.46] |
| rescue-off | Ironclad | +2.00 [-0.70, +4.70] | +0.30 [-0.40, +1.00] | +0.36 [-0.06, +0.77] |
| rescue-off | Silent | +0.50 [-1.60, +2.50] | +0.00 [+0.00, +0.00] | +0.53 [+0.11, +0.93] |
| boost-rescue | Ironclad | -0.90 [-2.90, +1.10] | +0.00 [-0.70, +0.70] | -0.28 [-0.56, +0.01] |
| boost-rescue | Silent | +1.20 [-0.20, +2.70] | +0.10 [+0.00, +0.30] | -0.38 [-0.62, -0.12] |

### Draft policy

[Community reference](spirejoy/V8_FORK_RESULTS.md) uses a Spire Codex v0.111.0 aggregate of 30,624 Ironclad and 25,772 Silent runs. Entries count selections per offer. Skip is per reward menu. Patches, opportunities and survival differ. No target frequencies are imposed.

| Card | Community | binary | practice | parent | imitate | rescue | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 35.5% (66/186) | 54.0% (115/213) | 46.0% (108/235) | 51.7% (119/230) | 45.8% (114/249) | 31.4% (75/239) | 51.7% (122/236) |
| Juggling | 11.1% | 25.4% (47/185) | 16.2% (33/204) | 18.7% (46/246) | 31.0% (78/252) | 22.7% (60/264) | 18.0% (44/245) | 29.3% (75/256) |
| Stoke | 49.7% | 16.1% (5/31) | 13.3% (4/30) | 24.1% (13/54) | 11.7% (7/60) | 20.8% (11/53) | 34.9% (15/43) | 22.0% (11/50) |
| Thrash | 39.7% | 16.0% (4/25) | 30.3% (10/33) | 20.0% (11/55) | 32.1% (18/56) | 27.3% (15/55) | 33.3% (16/48) | 21.4% (12/56) |
| Ironclad skip | — | 23.3% (1453/6248) | 7.3% (517/7115) | 4.7% (382/8198) | 4.2% (344/8154) | 5.1% (416/8155) | 4.8% (383/7901) | 4.9% (395/8067) |
| Acrobatics | 45.0% | 40.4% (67/166) | 54.5% (90/165) | 47.7% (93/195) | 46.1% (89/193) | 46.6% (83/178) | 24.0% (46/192) | 47.1% (88/187) |
| Adrenaline | 76.0% | 20.0% (2/10) | 45.0% (9/20) | 33.3% (13/39) | 36.4% (12/33) | 47.6% (10/21) | 55.0% (11/20) | 27.3% (6/22) |
| Corrosive Wave | 13.0% | 43.8% (7/16) | 55.2% (16/29) | 44.0% (11/25) | 70.8% (17/24) | 48.4% (15/31) | 29.4% (5/17) | 48.0% (12/25) |
| Envenom | 28.1% | 26.3% (5/19) | 20.0% (4/20) | 47.5% (19/40) | 41.5% (17/41) | 44.4% (16/36) | 9.7% (3/31) | 51.6% (16/31) |
| Grand Finale | 3.7% | 13.3% (2/15) | 31.2% (5/16) | 40.0% (14/35) | 12.9% (4/31) | 12.5% (3/24) | 32.0% (8/25) | 20.7% (6/29) |
| Master Planner | 15.2% | 9.5% (2/21) | 29.6% (8/27) | 37.5% (15/40) | 29.0% (9/31) | 30.6% (11/36) | 20.0% (7/35) | 39.5% (15/38) |
| Prepared | 37.7% | 31.8% (161/507) | 56.8% (312/549) | 50.5% (322/637) | 55.5% (348/627) | 55.4% (332/599) | 41.2% (249/604) | 54.6% (325/595) |
| Silent skip | — | 24.4% (1341/5506) | 6.2% (375/6067) | 5.0% (342/6850) | 3.5% (233/6732) | 3.8% (252/6644) | 3.5% (236/6671) | 3.9% (261/6726) |

Disabling the graph changes the top choice on 2,915/8,155 (35.7%) Ironclad and 1,942/6,644 (29.2%) Silent menus encountered by rescue. On a separate historical panel, disagreement counts strict pairwise reversals. Stop AUC compares skip rankings across menus with opposite simulated returns to skipping. Graph weight can change rankings without changing this stop score.

| Hero | Actor | Menus | Top flips | Raw disagreement | With graph | Skip mass | Stop AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent | 160 | 39 | 93/188 | 12/188 | 3.8% | 0.688 |
| Ironclad | imitate | 160 | 36 | 92/188 | 14/188 | 3.2% | 0.705 |
| Ironclad | rescue | 160 | 37 | 94/188 | 16/188 | 3.4% | 0.684 |
| Ironclad | boost | 160 | 44 | 94/188 | 0/188 | 3.4% | 0.684 |
| Silent | parent | 160 | 42 | 89/181 | 9/181 | 4.4% | 0.655 |
| Silent | imitate | 160 | 43 | 87/181 | 9/181 | 3.2% | 0.606 |
| Silent | rescue | 160 | 43 | 86/181 | 11/181 | 3.0% | 0.593 |
| Silent | boost | 160 | 49 | 86/181 | 2/181 | 3.0% | 0.593 |

Of the 11 rescue runs picking Master Planner, 10 held at most one member of the graph's first discard-support group at pickup. Just two runs recorded a play. In 15 runs picking Corrosive Wave, six of eight with a draw-group member used the card, compared with one of seven without. The graph groups cover selected support relationships only. These are small descriptive samples.

### What transfers

The table shows fight clear rates at independent historical Act 2 starts averaged over six streams. Fourth includes the fourth battle regardless of outcome. Loss selects a failure from battle three onward. The groups overlap. Standard, net, cold, reserve and saving use the parent with ordinary search, no search, lower temperature, higher potion cost or both changes. Other columns use the two trained extensions.

| Hero | Subset | N | standard | net | cold | reserve | saving | imitate | rescue | imitate_net | rescue_net |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | fourth | 55 | 72.7% | 44.5% | 72.1% | 74.2% | 73.6% | 73.6% | 74.2% | 46.7% | 47.0% |
| Ironclad | loss | 61 | 15.6% | 3.3% | 16.9% | 16.1% | 18.6% | 16.9% | 19.4% | 4.4% | 4.1% |
| Silent | fourth | 42 | 59.5% | 33.7% | 59.1% | 60.7% | 59.9% | 59.1% | 60.7% | 34.5% | 33.3% |
| Silent | loss | 61 | 9.6% | 0.8% | 8.7% | 9.8% | 8.5% | 6.3% | 9.8% | 0.5% | 0.8% |

The next table measures the change in the gap between average log probabilities of winning and losing actions, in nats per decision times 100. Search offsets, observations and actions stay fixed. Only mixed outcomes qualify. Both heroes show a positive change on training data. The held intervals for rescue minus imitate include zero.

| Hero | Split | Openings | Fights | Choices | Imitate − parent | Rescue − parent | Rescue − imitate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | train | 40 | 43 | 5782 | +1.05 [-0.73, +3.08] | +2.61 [+1.21, +4.09] | +1.56 [+0.62, +2.45] |
| Ironclad | hold | 26 | 27 | 4247 | -0.81 [-2.83, +1.18] | -0.31 [-2.25, +1.40] | +0.50 [-0.49, +1.42] |
| Silent | train | 42 | 44 | 8291 | +0.65 [-0.49, +1.85] | +2.16 [+1.08, +3.30] | +1.51 [+0.67, +2.34] |
| Silent | hold | 19 | 19 | 4258 | -0.96 [-2.27, +0.17] | -1.14 [-2.21, -0.15] | -0.17 [-0.89, +0.57] |

### Which tower changed performance?

Two post-hoc arms swap only one inference tower between parent and rescue. Each export includes its own copy of the shared block. Effects average across the two settings of the other tower. Interaction is a difference of differences. Units are percentage points or J times 100.

| Hero | Metric | Parent | Build only | Combat only | Both | Build effect | Combat effect | Interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | act1 | 21.4% | 21.5% | 20.7% | 20.3% | -0.15 [-2.00, +1.70] | -0.95 [-3.45, +1.45] | -0.50 [-3.50, +2.40] |
| Ironclad | act2 | 0.7% | 0.7% | 1.3% | 0.9% | -0.20 [-0.65, +0.25] | +0.40 [-0.30, +1.10] | -0.40 [-1.20, +0.40] |
| Ironclad | elite_clear | 56.7% | 57.0% | 59.4% | 58.0% | -0.55 [-2.55, +1.40] | +1.85 [-0.80, +4.40] | -1.70 [-4.30, +0.80] |
| Ironclad | boss_reach | 54.6% | 55.5% | 54.8% | 53.9% | +0.00 [-2.05, +2.05] | -0.70 [-3.40, +1.95] | -1.80 [-4.60, +1.10] |
| Ironclad | complete_j | 0.2329 | 0.2315 | 0.2345 | 0.2302 | -0.29 [-0.66, +0.07] | +0.02 [-0.37, +0.42] | -0.29 [-0.76, +0.17] |
| Silent | act1 | 12.1% | 10.1% | 11.2% | 9.6% | -1.80 [-3.05, -0.50] | -0.70 [-2.65, +1.15] | +0.40 [-2.10, +2.80] |
| Silent | act2 | 0.1% | 0.0% | 0.3% | 0.0% | -0.20 [-0.40, -0.05] | +0.10 [-0.10, +0.30] | -0.20 [-0.60, +0.20] |
| Silent | elite_clear | 43.7% | 43.1% | 42.2% | 43.7% | +0.45 [-1.35, +2.20] | -0.45 [-3.45, +2.50] | +2.10 [-0.90, +5.00] |
| Silent | boss_reach | 39.0% | 38.9% | 37.8% | 36.8% | -0.55 [-2.45, +1.30] | -1.65 [-4.45, +1.20] | -0.90 [-3.80, +2.00] |
| Silent | complete_j | 0.2714 | 0.2734 | 0.274 | 0.2746 | +0.12 [-0.22, +0.46] | +0.19 [-0.26, +0.64] | -0.14 [-0.67, +0.36] |

The Silent's Act 1 regression is larger on the build side. Replaying the same boss with different actions rarely finds a winning path. The following diagnostic rewinds 23 training failures with the frozen parent and 16 fresh streams at each depth. It includes paths lost before the boss. Different draft sequences can reflect different offers as well as choices. This experiment cannot isolate the causal effect of drafting.

| Hero | Rewind | States | Attempts | Saw draft | Reached | Cleared | Any clear | New sites | Clear with different picks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 0 | 18 | 288 | 0 | 288 | 4 | 2 | 0 | 0 |
| Ironclad | 1 | 18 | 288 | 252 | 252 | 13 | 5 | 4 | 12 |
| Ironclad | 3 | 18 | 288 | 270 | 198 | 22 | 9 | 9 | 21 |
| Silent | 0 | 5 | 80 | 0 | 80 | 0 | 0 | 0 | 0 |
| Silent | 1 | 5 | 80 | 79 | 79 | 0 | 0 | 0 | 0 |
| Silent | 3 | 5 | 80 | 77 | 36 | 3 | 2 | 2 | 3 |

### Card use

Natural replays track later battle access, use and repeated use within a fight. The last two columns average probability mass when the card is legally playable at a multi-action decision.

| Card | Actor | Picked runs | Later fight | Used | Repeated | Menus | Chosen | Plays | Raw mass | With search |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACROBATICS | imitate | 85 | 85 | 79 | 44 | 1280 | 269 | 269 | 18.0% | 21.1% |
| ACROBATICS | rescue | 82 | 82 | 76 | 48 | 1173 | 290 | 291 | 23.1% | 24.1% |
| ADRENALINE | imitate | 12 | 12 | 12 | 0 | 106 | 34 | 38 | 33.0% | 28.3% |
| ADRENALINE | rescue | 10 | 10 | 10 | 0 | 123 | 43 | 43 | 32.3% | 32.2% |
| BLOODLETTING | imitate | 115 | 115 | 110 | 89 | 2082 | 693 | 698 | 33.0% | 33.5% |
| BLOODLETTING | rescue | 111 | 111 | 104 | 76 | 1966 | 655 | 657 | 32.6% | 33.6% |
| CORROSIVE_WAVE | imitate | 17 | 17 | 7 | 2 | 204 | 14 | 14 | 12.1% | 8.2% |
| CORROSIVE_WAVE | rescue | 15 | 15 | 7 | 1 | 207 | 13 | 18 | 6.8% | 6.1% |
| GRAND_FINALE | imitate | 4 | 4 | 2 | 0 | 4 | 2 | 2 | 18.5% | 35.8% |
| GRAND_FINALE | rescue | 3 | 3 | 1 | 0 | 2 | 1 | 1 | 34.0% | 34.1% |
| JUGGLING | imitate | 77 | 77 | 51 | 0 | 1073 | 102 | 104 | 11.7% | 10.2% |
| JUGGLING | rescue | 58 | 58 | 39 | 0 | 889 | 85 | 89 | 10.2% | 10.1% |
| MASTER_PLANNER | imitate | 9 | 9 | 0 | 0 | 58 | 0 | 0 | 2.0% | 0.3% |
| MASTER_PLANNER | rescue | 11 | 11 | 2 | 0 | 96 | 2 | 2 | 3.4% | 0.8% |
| PREPARED | imitate | 302 | 302 | 295 | 248 | 5905 | 2053 | 2053 | 36.2% | 34.9% |
| PREPARED | rescue | 295 | 295 | 291 | 247 | 5387 | 1931 | 1939 | 35.9% | 35.0% |
| STOKE | imitate | 7 | 7 | 7 | 2 | 82 | 19 | 19 | 22.2% | 22.9% |
| STOKE | rescue | 11 | 11 | 10 | 2 | 171 | 33 | 35 | 18.8% | 21.0% |
| THRASH | imitate | 18 | 18 | 16 | 10 | 269 | 87 | 90 | 31.9% | 34.6% |
| THRASH | rescue | 15 | 15 | 13 | 12 | 224 | 68 | 70 | 29.9% | 30.0% |

For a post-hoc check, the first eligible decision after pickup branches over every legal action with six fresh streams. Outcomes are weighted by the original action probabilities within each group. Differences compare playing immediately with deferring for one decision. Effects count recorded generation, marks or ticks. Discard chains use battle-wide event links to effective hits. Neither proves direct card attribution. Rare pickups limit precision.

| First opportunity | Arm | Valid | Seen | Trials | Play now | Defer | Clear pp | Effect pp | Discard chain pp | Three pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CORROSIVE_WAVE | imitate | 17 | 17 | 798 | 76.5% | 76.6% | -0.10 [-0.31, +0.00] | +2.95 [-6.84, +17.65] | +1.10 [+0.00, +3.05] | -0.37 [-4.59, +4.18] |
| MASTER_PLANNER | imitate | 7 | 7 | 396 | 71.4% | 71.4% | +0.00 [+0.00, +0.00] | +28.57 [+2.38, +61.96] | +3.06 [+0.00, +9.17] | +6.57 [+0.07, +16.21] |
| CORROSIVE_WAVE | rescue | 15 | 15 | 642 | 81.1% | 81.2% | -0.10 [-0.31, +0.00] | +8.24 [-0.00, +23.15] | -5.36 [-15.94, +0.00] | -0.72 [-4.40, +2.89] |
| MASTER_PLANNER | rescue | 11 | 11 | 492 | 65.2% | 71.2% | -6.07 [-18.19, +0.00] | +34.85 [+10.61, +62.12] | +3.02 [+0.00, +7.56] | +0.57 [-8.02, +8.92] |

The 11 rescue starts for Master Planner cover 492 paired action continuations. Immediate play increases recorded effects by 34.85 percentage points. The change in clearing three fights is +0.57 pp with a 95% interval from −8.02 to +8.92 pp. Varying a single play leaves the earlier draft unchanged.

## Reproduction

The commands below assume the research workspace has the local simulator, upstream self-play archives, checkpoints and matching digests. The public repository includes source and summary data. Large local runs, actor weights and game assets are excluded. Use a fresh output directory for training. The release script verifies exported actors for both heroes before writing the offline Apple Silicon package.

~~~sh
cd spirejoy
uv run --locked python g117_encounters.py 7
uv run --locked python g117_replay.py 7 train hold
uv run --locked --with torch python g117_train.py imitate 3
uv run --locked --with torch python g117_train.py rescue 3
uv run --locked --with torch python g117_proof.py
uv run --locked --with torch python g117_audit.py
uv run --locked python g117_bankstats.py
uv run --locked python g117_compare.py 4
uv run --locked --with torch python g117_signal.py 2
uv run --locked python g117_forks.py 3
uv run --locked python g117_rewind.py 2
uv run --locked python g117_play.py 8
uv run --locked python g117_cross.py 4
uv run --locked python g117_receipts.py 3 rescue imitate
uv run --locked python g117_activation.py 4
uv run --locked --with torch python g117_report.py
uv run --locked --with torch python g117_release.py
~~~
