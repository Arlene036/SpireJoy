# SpireJoy · Graph 6

A graph-conditioned policy for simulated A10 runs with the Ironclad and Silent. **The graph changes draft choices. Higher gain did not improve the highlight rate in this sample.** The 2× policy scored 44 wins and 8 proxy highlights in 64 starts. The same trained towers with graph lookup off recorded 45 wins and 14 highlights. This is an offline research build. The in-game assistant is unchanged.

## Architecture

```text
BUILD INPUT TOKENS
[run • role, act, floor, HP, gold] [boss] [map] [potion] [relic] ...
[deck card A ×2] [deck card B+] ... [offer A] [offer B+] [offer C] [skip]

COMBAT INPUT TOKENS
[run] [player] [enemy] [power] [hand A] [hand B+] [pile C] ...
[play A → target] [play B] [end turn]

          ID + section + category embeddings
         + MLP(numeric fields, static features)
                     [x₀] [x₁] ... [xₙ]   width 256
                             │
          ┌──── Shared frozen Transformer × 3 ────┐
          │ U = RMSNorm(X)                       │
          │ Q = U Wq     K = U Wk     V = U Wv   │
          │ Y = X + SelfAttention(Q,K,V)  4 × 64 │
          │ X′= Y + SwiGLU(RMSNorm(Y)) 256→704→256
          └──────────────────┬───────────────────┘
             ┌───────────────┴──────────────────┐
       BUILD TOWER                        COMBAT TOWER
  Block 4B + RMSNorm                 Block 4C + RMSNorm
  Q from state and options           Q from state and actions
  K,V from visible tokens            K,V from visible tokens
  SiLU(option + kind + state)        SiLU(option + kind + state)
     ┌──────────┴──────────┐                    │
 Draft 256→1        Other build 256→1      Combat 256→1
 [z₁] [z₂] ...                 (no graph readout)
     │
     +   RELATION POOLING FOR EACH OFFER • 16 trainable parameters
     │   F [null] [held A → missing role → offer] [held B → ...] ...
     │   H [null] [offer → need 1 → held group] [offer → need 2 → ...] ...
     │   Each direction has shared score u·x and value v·x
     │   Attention pooled over matching groups plus a zero null
     │   Δ = act weight × gain × (F + H)
     │
 Conditional draft scores preserving local skip
     │
 PPO on all three heads + fork ranking on draft

INDEPENDENT TERMINAL SCORER
 Simulator events + outcome → JoyRM 16 → one return per run
```

Both characters share parameters. The build and combat towers update their final blocks and action heads together. The graph contributes a learned residual to legal card scores during sampling, PPO recomputation and fork ranking. The first attention pool uses held cards, acquisition order, duplicate count and coverage of each missing function. The second measures how much support an offer would already have. Unknown links contribute zero. Skip keeps its original probability during sampling and its local take or skip decision during greedy evaluation.

The independent [JoyRM 16 scorer](spirejoy/JOYRM16.md) reads combat events and outcome after graph diagnostics are removed. Only terminal returns enter the policy loss. The reward is $W(0.10+0.90J^2)$, where $J$ measures output, resource use, synergy, realization, reuse and a capped playstyle bonus. The win-only control uses $W$ in both losses for this fine-tuning round. No human decisions or ratings enter training. Graph agreement, individual card names, deck size, skips and remaining HP receive no direct reward.

## Does the policy use the graph?

During sampling, removing the 1×, 2× and 3× guidance at the same random draw changed 127/1,306, 239/1,333 and 309/1,301 choices on each policy’s respective paths. Holding the 2× towers and 941 menus fixed, turning the graph on at the three gains changed 105, 162 and 210 decisions. After training separately at 3×, disabling the graph changed 206 of the same 941 choices.

On the same fixed menus, the bare 2× towers and the no-graph control made 13 card-to-card substitutions and 18 changes involving skip. Of the 13 substitutions only four favored higher initial graph support. The network’s independent use of graph relations remains unproven.

## Matched evaluation

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| Win only | 43/64 (67.2%) | 11/43 (25.6%) | 11/64 (17.2%) | 22 · 8 | 21 · 3 | 0 |
| JoyRM without graph | 43/64 (67.2%) | 10/43 (23.3%) | 10/64 (15.6%) | 22 · 6 | 21 · 4 | 0 |
| 1× graph | 42/64 (65.6%) | 10/42 (23.8%) | 10/64 (15.6%) | 24 · 8 | 18 · 2 | 0 |
| 2× graph | 44/64 (68.8%) | 8/44 (18.2%) | 8/64 (12.5%) | 24 · 5 | 20 · 3 | 0 |
| 2× trained, graph off | 45/64 (70.3%) | 14/45 (31.1%) | 14/64 (21.9%) | 23 · 10 | 22 · 4 | 0 |
| Inference only | 47/64 (73.4%) | 11/47 (23.4%) | 11/64 (17.2%) | 24 · 6 | 23 · 5 | 0 |
| Rotated control | 44/64 (68.8%) | 11/44 (25.0%) | 11/64 (17.2%) | 24 · 9 | 20 · 2 | 0 |
| Exploratory 3× graph | 45/64 (70.3%) | 7/45 (15.6%) | 7/64 (10.9%) | 24 · 6 | 21 · 1 | 0 |

Each arm uses the same 32 starts per character. The exploratory 3× arm was added after initial results and reuses these starts. The 2× change in highlights per start against JoyRM without graph was -3.12 [-14.06, +7.81] percentage points, with a paired 95% bootstrap interval. A frozen gameplay proxy measures highlights. No human enjoyment rate was measured. The target of over 70% highlights among wins remains unmet.

In a separate intervention on 15 disagreements, all 60 legal actions were continued once. Only the first choice varied and the 2× policy handled all later decisions. The graph and bare choices each led to nine wins, with two and five highlights respectively.

## Reproduction

All arms start at the same JoyRM-trained checkpoint. Each uses 32 training starts per character, three full-batch PPO updates, and the same ranking set with 510 parent-policy continuations. The graph is from v0.115.0 and the simulator uses v0.111.0. A name match cannot establish identical effects across versions. The single-player adapter removes unreachable co-op targets.

[Architecture, loss, card-level comparisons and commands](spirejoy/GRAPH6.md) · [Training](spirejoy/g6_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Paired results](spirejoy/results/graph6.json) · [Exploratory 3× evaluation](spirejoy/results/graph6-extra.json) · [Fixed menus](spirejoy/results/graph6-probe.json) · [Forks](spirejoy/results/graph6-fork.json) · [Combat diagnostics](spirejoy/results/graph6-diagnostics.json)

The local Apple Silicon bundle includes six sets of tower weights, eight policy configurations, a standalone terminal scorer and an interactive viewer. The repository contains code and aggregate reports. Reproduction requires local simulator builds and checkpoints.
