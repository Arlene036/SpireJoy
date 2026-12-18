# SpireJoy · Graph-conditioned deck building and combat

The policy learns to identify directed relationships between existing cards and new offers. On 1,172 held-out comparisons, its first build attention head ranked the linked source higher **73.6%** of the time, compared with 49.0% without graph training. In 941 fixed menus with external guidance disabled, the learned head changed 20 first choices and switched to a more strongly supported card five times.

Increasing the ranking teacher from 3 to 6 changed more decisions. A shuffled teacher produced at least as much movement. Transfer to actual card choices remains unproven. The no-graph control recorded 71 wins and 18 proxy highlights across 96 starts. The same edge-trained policy recorded 70 wins and 15 highlights without inference guidance and 69 wins and 18 highlights with it. Rank ×3 and Rank ×6 each yielded 15 highlights. Their paired difference per start was 0.00 percentage points with a 95% bootstrap interval of −7.29 to +7.29 points. The target of more than 70% highlights among wins remains unmet.

On the actual 3R paths, removing the inference bias one menu at a time would change **243 of 2,048 choices** (163/1,038 Ironclad and 80/1,010 Silent). All changes were between cards. This immediate effect is separate from the 20 changes on the fixed panel with external bias disabled.

## Policy and reward

One Transformer handles both Ironclad and Silent. Three shared blocks are frozen. A build tower and a combat tower update their last attention blocks and action heads on the same simulated runs. The first build head learns to rank a graph neighbor above another existing card for the same offer. The graph links source cards to needs and candidate options. The context experiment holds the offer fixed while changing the deck. Only the 3R evaluation applies a graph bias at inference.

```text
                   PUBLIC STATE  •  ONE BOX PER TOKEN

Build    [run / HP / gold / act / floor] [boss] [map] [potion] [relic] ...
         [deck A ×2] [deck B+] ... [offer A] [offer B+] [offer C] [skip]
Combat   [run] [player] [enemy] [power] [hand A] [hand B] [pile C] ...
         [play A → enemy] [play B] [end turn]

              ID + section + category embeddings for each token
               numeric fields + static features → MLP → 256
                                  │
                   [x₀] [x₁] ... [xₙ]    width 256
                                  │
             ┌────── Frozen shared Transformer × 3 ───────┐
             │ U = RMSNorm(X)                             │
             │ Q = U Wq          K = U Wk       V = U Wv  │
             │ Y = X + SelfAttention(Q,K,V)   4 × 64      │
             │ Z = Y + SwiGLU(RMSNorm(Y))  256 → 704 → 256│
             └────────────────────┬───────────────────────┘
                                  │
                  ┌───────────────┴───────────────┐
             BUILD TOWER                     COMBAT TOWER
        Transformer 4B + norm           Transformer 4C + norm
       ┌────────────────────────┐       ┌───────────────────────┐
       │ Head 0                 │       │ 4 self-attention heads│
       │ Q ← offered card       │       │ Q ← action, state     │
       │ K,V ← visible tokens   │       │ K,V ← visible tokens  │
       │ Heads 1,2,3 → standard │       │ Residual + SwiGLU     │
       │ Residual + SwiGLU      │       └───────────┬───────────┘
       └───────────┬────────────┘                   │
           [option] [state] [kind]          [option] [state] [kind]
              SiLU fusion 256                  SiLU fusion 256
            ┌──────┴──────┐                         │
       Draft 256→1   Other build 256→1        Combat 256→1
            │              │                        │
       [z₁] ... [zₙ]   one scalar per legal option in active head

Directed graph          existing card s → need group → possible card t
  Relation loss         Q(offer t)·[K(linked s) − K(other s)] / 8
  Ranking experiment    card scores conditioned on order and unmet needs
  Context experiment    same offers, different states, score differences

Separate rule model     simulator event logs → JoyRM 16 → terminal return
```

The independent [JoyRM 16 scorer](spirejoy/joyrm/joy16.py) consumes combat events at the end of the run. It pays zero on losses. Wins pay $0.1+0.9J^2$ for bounded build and combat score $J$. Following the graph, taking named cards, skipping, deck size and remaining HP do not directly earn rewards. No human gameplay decisions or community pick rates enter training.

## Paired A10 results

Each model faces 48 Ironclad and 48 Silent starts on reused development panels. W counts confirmed wins and H counts wins flagged by a frozen [Pulse threshold](spirejoy/pulse_reward.py). The two scorers share some event inputs. One win-only Ironclad run reached a turn limit. It counts as a start with no confirmed win. See [matched complete cases](spirejoy/results/graph4-caps.json).

| Model | Policy folder | Wins / starts | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- | --- |
| Win only | `edgewin` | 68/96 (70.8%) | 17/68 (25.0%) | 17/96 (17.7%) | 33 · 9 | 35 · 8 |
| No graph | `edgeplain` | 71/96 (74.0%) | 18/71 (25.4%) | 18/96 (18.8%) | 36 · 9 | 35 · 9 |
| Edge attention | `edgelink` | 70/96 (72.9%) | 15/70 (21.4%) | 15/96 (15.6%) | 35 · 9 | 35 · 6 |
| Shuffled sources | `edgefake` | 67/96 (69.8%) | 16/67 (23.9%) | 16/96 (16.7%) | 35 · 9 | 32 · 7 |
| Rank ×3 | `edge3` | 72/96 (75.0%) | 15/72 (20.8%) | 15/96 (15.6%) | 35 · 9 | 37 · 6 |
| Rank ×6 | `edge6` | 69/96 (71.9%) | 15/69 (21.7%) | 15/96 (15.6%) | 34 · 9 | 35 · 6 |
| Shuffled rank ×6 | `edgeperm` | 70/96 (72.9%) | 16/70 (22.9%) | 16/96 (16.7%) | 34 · 10 | 36 · 6 |
| Context pairs | `edgecontext` | 68/96 (70.8%) | 16/68 (23.5%) | 16/96 (16.7%) | 34 · 9 | 34 · 7 |
| Reversed pairs | `edgereverse` | 69/96 (71.9%) | 15/69 (21.7%) | 15/96 (15.6%) | 34 · 7 | 35 · 8 |
| Edge attention + 3R | `edgelink` | 69/96 (71.9%) | 18/69 (26.1%) | 18/96 (18.8%) | 34 · 10 | 35 · 8 |

All fits start from a shared JoyRM-trained parent. Win only describes the current fine-tuning objective. The common parent supplies 64 separate training runs. Every legal action at 64 sampled menus gets two continuations, producing 510 terminal returns. PPO sees only natural trajectories. The fork loss compares actions within a menu. Ranking ×3 and ×6 use a soft graph teacher during training, with a cap on policy drift. 3R reranks cards at inference and preserves the local take or skip choice. Shared seeds reduce noise but do not establish generalization. No human enjoyment score has been measured.

## Code and local use

[Full report and reproduction commands](spirejoy/GRAPH4.md) · [Aggregate results](spirejoy/results/graph4.json) · [Directed graph](spirejoy/knowledge/README.md) · [Training](spirejoy/g4_fit.py) · [Transfer](spirejoy/g4_distill.py) · [Context pairs](spirejoy/g4_context.py) · [Evaluation](spirejoy/g4_eval.py)

The local Apple Silicon bundle includes nine policy checkpoints, the standalone scorer, simulators and a searchable 941-menu comparison. The repository contains code and summary data. Local checkpoints and game data are required for training. The experiment leaves the deployed in-game assistant unchanged.
