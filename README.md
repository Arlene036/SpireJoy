# SpireJoy · Graph-guided deck building and combat

The graph changes decisions. Its benefit to players remains unverified. On 96 A10 development starts, the jointly trained, graph-guided policy recorded **73 wins and 20 proxy highlights**. On 48 new starts it recorded **34 wins and 6 highlights**, compared with **37 wins and 10 highlights** for the no-graph control. The new candidate remains an offline experiment. No in-game assistant was changed.

## What the policy uses

```text
BUILD INPUTS
[run • role, act, floor, HP, gold] [boss] [map] [potion] [relic] ...
[deck card A ×2] [deck card B+] ... [offer A] [offer B+] [offer C] [skip]

COMBAT INPUTS
[run] [player] [enemy] [power] [hand A] [hand B+] [pile C] ...
[play A → target] [play B] [end turn]

      Each visible token = ID + section + category embeddings
                         + MLP(numeric fields, static features)
                       [x₀] [x₁] ... [xₙ]      width 256
                                 │
              ┌──── Frozen Transformer blocks × 3 ────┐
              │ U = RMSNorm(X)                       │
              │ Q = U Wq     K = U Wk     V = U Wv   │
              │ Y = X + SelfAttention(Q,K,V)  4 × 64 │
              │ X′= Y + SwiGLU(RMSNorm(Y))  256→704→256
              └──────────────────┬───────────────────┘
                 ┌───────────────┴─────────────────┐
         BUILD TOWER                         COMBAT TOWER
   Block 4B + RMSNorm                     Block 4C + RMSNorm
   Q from state and options               Q from state and actions
   K,V from all visible tokens            K,V from all visible tokens
   SiLU(option + kind + state)            SiLU(option + kind + state)
      ┌─────────┴──────────┐                       │
   Draft 256→1       Other build 256→1       Combat 256→1
   [z₁] [z₂] ...           │                       │
      │                    └── unchanged by guide ─┘
      +  Directed graph bias on legal cards
         [held A] → [need] → [offer B]          forward
         [offer B] → [need] → [held C]          coverage
      │
   Conditional card ranking • preserve local skip

SEPARATE TERMINAL REWARD
   Simulator events + outcome → JoyRM 16 → joint PPO and fork ranking

OPTIONAL RELATION MEMORY
   Frozen ID and static features → 5 group queries × 32 and one key × 32
   Sign of query · key → recovered directed groups → same ranking module
```

Both characters share a Transformer trunk. Build and combat update their final blocks and action heads together. During sampling and PPO recomputation, the draft head uses a directed graph to rank legal cards. One direction covers missing functions of cards already acquired. The other checks how many of the offered card’s functional groups the current deck can support. The combined score is $F+(1-F)H$. Its multiplier is 6, 4 or 2 in acts one, two and three. Training preserves the probability of skipping. Greedy inference preserves the local take or skip decision.

All policies start from a shared JoyRM-trained parent. Each training arm uses 32 simulated runs per character and three PPO updates. A shared auxiliary loss ranks all 255 legal choices across 64 sampled states using two parent-policy continuations per choice. The separate JoyRM 16 rule model reads terminal combat evidence. It rewards effective output, engine use, synergy, realization, resource conversion and reuse. The return is $W(0.10+0.90J^2)$. Win only uses the binary outcome in both losses for this round. Card names, graph agreement, deck size, skips, remaining HP and human decisions receive no direct rewards.

## Does the graph change the network?

On the guided policy’s own development paths, removing the guide locally changes 231 of 2,000 multi-option decisions, all between cards. On 941 fixed menus, removing the guide changes 111 choices. Comparing the trained policies with both guides off gives 44 changes including 13 direct card substitutions. Five moved toward greater graph support and six moved away. Independent learning by the policy remains inconclusive.

The optional relation module recovers all 1,195 directed links after seeing the whole graph. With both directions of selected pairs withheld, it recovers 54 of 265 hidden links and introduces 74 false positives. The local runner reconstructs the learned relations from frozen projections. Disabling the guide removes this input.

## Results on new openings

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
|---|---|---|---|---|---|---|
| Both directions | 34/48 (70.8%) | 6/34 (17.6%) | 6/48 (12.5%) | 16 · 3 | 18 · 3 | 0 |
| No graph | 37/48 (77.1%) | 10/37 (27.0%) | 10/48 (20.8%) | 19 · 4 | 18 · 6 | 0 |
| Win only | 37/48 (77.1%) | 9/37 (24.3%) | 9/48 (18.8%) | 19 · 3 | 18 · 6 | 0 |
| Inference only | 32/48 (66.7%) | 10/32 (31.2%) | 10/48 (20.8%) | 18 · 5 | 14 · 5 | 0 |


The first three arms were locked before evaluation. The inference-only arm is a supplemental check. Relative to no graph, the change in highlights per start for the two-direction policy was −8.33 percentage points, with a paired 95% bootstrap interval of −20.83 to +4.17 points.

## Development panel

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
|---|---|---|---|---|---|---|
| Win only | 68/96 (70.8%) | 17/68 (25.0%) | 17/96 (17.7%) | 33 · 9 | 35 · 8 | 1 |
| No graph | 71/96 (74.0%) | 18/71 (25.4%) | 18/96 (18.8%) | 36 · 9 | 35 · 9 | 0 |
| Both directions | 73/96 (76.0%) | 20/73 (27.4%) | 20/96 (20.8%) | 36 · 11 | 37 · 9 | 0 |
| Both trained, guide off | 71/96 (74.0%) | 20/71 (28.2%) | 20/96 (20.8%) | 36 · 13 | 35 · 7 | 0 |
| Inference only | 70/96 (72.9%) | 23/70 (32.9%) | 23/96 (24.0%) | 33 · 12 | 37 · 11 | 0 |
| Forward only | 74/96 (77.1%) | 19/74 (25.7%) | 19/96 (19.8%) | 38 · 11 | 36 · 8 | 0 |
| Forward trained, guide off | 75/96 (78.1%) | 17/75 (22.7%) | 17/96 (17.7%) | 38 · 12 | 37 · 5 | 0 |
| Rotated training, guide off | 66/96 (68.8%) | 18/66 (27.3%) | 18/96 (18.8%) | 33 · 11 | 33 · 7 | 0 |
| Rotated control | 65/96 (67.7%) | 12/65 (18.5%) | 12/96 (12.5%) | 32 · 6 | 33 · 6 | 0 |


Highlights use a frozen gameplay proxy with some evidence in common with the training scorer. No human enjoyment rating was collected. The goal of more than 70% highlights among wins remains unmet. Capped starts remain in the denominator. The graph is from v0.115.0 and the simulator runs v0.111.0. Single-player mode in the local runner optionally filters three co-op targets. Tables use the original experimental mapping.

## Reproduction and local use

[Architecture, loss, card distributions and commands](spirejoy/GRAPH5.md) · [Paired results](spirejoy/results/graph5.json) · [New openings](spirejoy/results/graph5-replication.json) · [Directed graph](spirejoy/knowledge/README.md) · [Training](spirejoy/g5_fit.py) · [Scorer](spirejoy/joyrm/joy16.py) · [Independent checks](spirejoy/g5_evidence.py)

The local Apple Silicon bundle contains five policy variants, the frozen relation module, JoyRM 16, replay tools and an interactive comparison of 941 menus. The repository includes the code and aggregate reports. Training requires local simulator builds and checkpoints.
