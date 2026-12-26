# SpireJoy · Scratch 41

A dual-tower Transformer trains on simulated A10 games for Ironclad and Silent. The model uses a separate rule-based terminal reward and a directed knowledge graph for draft choices. The **strict two-stage** actor trains on joy alone, then on joy and full-run wins. Two additional actors test combat practice during fine-tuning.

**Research only.** No actor won a full game on 4,000 held-out starts. The best Act I count was 40. The joy proxy can improve even when combat outcomes remain poor. Human enjoyment and the fraction of wins rated joyful remain unknown. The live advisor is unchanged.

[Study protocol](spirejoy/GRAPH41_PLAN.md) · [Architecture and Chinese report](spirejoy/GRAPH41.md) · [Results](spirejoy/results/graph41.json) · [Card use](spirejoy/results/graph41-cards.json) · [Graph interventions](spirejoy/results/graph41-graph.json)

## Policy and inputs

~~~text
INPUT TOKENS   One bracket represents one entity or action
  Both     [hero, act, floor, HP, gold, A10] [boss] [map] [relic] [potion] ...
  Build    [deck A x2] [deck B+] [offer C+] [offer D] [offer E] [skip] ...
  Combat   [enemy] [power] [hand A] [pile] [play B on enemy] [end turn] ...

        ID, type, section + numeric MLP (incl. 48 static features)
                    [x0]  [x1]  [x2]  ...  [xn]       width 32
                                  |
              Shared Transformer block 1, 2 heads x 16
                U = RMSNorm(X)    Q,K,V = U Wq, U Wk, U Wv
                Y = X + SelfAttention(Q,K,V)
                H = Y + SwiGLU(RMSNorm(Y))    32 -> 80 -> 32
                                  |
                 +----------------+---------------+
                 |                                |
       Build Transformer 2B            Combat Transformer 2C
       attention, FFN, norm            attention, FFN, norm
                 |                                |
       [option, state, kind]            [option, state, kind]
           SiLU + linear                     SiLU + linear
                 |                                |
   graph -----> (+) draft only                    |
                 |                                |
           masked softmax                   masked softmax
                 |                                |
           P(build action)                 P(combat action)

 TRAINING ONLY    Recorded combat events -> independent rule model J
                  Complete victory bit W -> phase 2 only
                  Paired clipped PPO updates both towers and shared block
                  Optional fine-tuning practice with multiplier alpha
                    - paired fight clear and combat replays
                    - run milestones
~~~

The two heroes share all trainable parameters. The second block and action head specialize by decision type. Each token combines identifiers with public numerical features, including the fixed content table. Each legal action receives a score. The [directed graph](spirejoy/knowledge/README.md) adds a fixed draft offset for unmet demand and reverse supply. Missing mappings contribute zero. The simulator uses version 0.111.0 and the graph targets 0.115.0. Some interactions have no mapping.

All 209,810 learned parameters come from random initialization 401729. Training uses the game schema, static features and simulated actions. No author-trained policy, value network, player decisions, ratings or card preferences enter the optimizer. Deck size, HP, skipping and agreement with the graph have no reward.

## Objectives

The [independent rule scorer](spirejoy/joyrm/settled30.py) uses all observed turns and averages across fights at episode end, including losses. Its components are effective burst damage, resource chains, productive extra draws and reuse.

$$
J = \mathrm{mean}_{b}(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b)
$$

$$
R_{\mathrm{pre}} = 0.5J,\qquad R_{\mathrm{fine}} = 0.5(J+W),\qquad R_{\mathrm{control}}=W
$$

The binary signal $W$ requires a full run win. Every sampled training return had $W=0$, including legal draft continuations. Hence the strict treatment is indistinguishable from continued joy-only training on these samples. The victory-only actor took zero optimizer steps.

The [training procedure](spirejoy/g41_train.py) uses paired returns, all legal actions at sampled draft menus, clipped PPO and Adam. There are 2,048 natural games in pretraining and 4,096 in fine-tuning. Additional practice adds a capped progress term and two losses on simulated combat choices and repeated elite or boss attempts. The two practice arms share weights and Adam moments through fine-tuning update 64. One fades practice to zero by update 96. The other keeps practice on. Natural game counts match across final actors. Practice consumes additional simulator interactions.

## Held-out results

Each actor plays the same 2,000 openings per hero at temperature 1. Act counts are cumulative clears. Skips use all observed reward menus as the denominator.

| Policy | Full wins | Act I | Act II | Floor | Mean J | Skips |
| --- | --- | --- | --- | --- | --- | --- |
| victory41 | 0.0% (0/4000) | 0 | 0 | 1.76 | 0.0825 | 25.5% (752/2944) |
| joy41 | 0.0% (0/4000) | 1 | 0 | 5.84 | 0.1410 | 13.1% (1802/13705) |
| strict41 | 0.0% (0/4000) | 0 | 0 | 6.22 | 0.1686 | 0.2% (32/13984) |
| shared41 | 0.0% (0/4000) | 10 | 0 | 7.19 | 0.1697 | 0.8% (138/16807) |
| fade41 | 0.0% (0/4000) | 31 | 0 | 8.15 | 0.1989 | 0.4% (77/18170) |
| hold41 | 0.0% (0/4000) | 40 | 0 | 8.24 | 0.1880 | 0.010% (2/19882) |

The [tower swap](spirejoy/results/graph41-swap.json) changes one exported policy at a time. The [fixed menus](spirejoy/results/graph41-fixed.json) measure graph sensitivity. The [within-card diagnostic](spirejoy/results/graph41-context.json) removes the skip action and controls for recurring card identities. These are evaluation-only measurements.

## Local reproduction

Run from `spirejoy/` in the matching private simulator environment. The locked samplers scratch30, scratch32, scratch39, game schema and content tables must already be present. The replay validates the archived random-start self-play controls, logs and model hashes. The fixed-menu diagnostic also uses the local panel in `runs/g40/panel.json`. Game inputs, training records, large weights and private build products stay local. Use a clean output directory when repeating a training run.

~~~sh
# Recreate the random-root controls only if their local run assets are missing.
uv run --locked --with torch python g40_fresh.py fresh 6
uv run --locked --with torch python g40_fresh.py victory 6

# Restore Adam by reproducing joy-only training and verifying the trajectory.
uv run --locked --with torch python g41_resume.py 6
for arm in shared fade hold; do
  uv run --locked --with torch python g41_train.py "$arm" 4
done
uv run --locked python g41_eval.py 6 victory41 joy41 strict41 shared41 fade41 hold41
uv run --locked --with torch python g41_report.py
uv run --locked --with torch python g41_fixed.py
uv run --locked --with torch python g41_context.py
uv run --locked python g41_graph.py 4
uv run --locked python g41_swap.py 4
uv run --locked python g41_cards.py 4
uv run --locked python g41_receipts.py 4
uv run --locked python g41_release.py
~~~

The local Apple Silicon kit defaults to `fade41` and includes a simulator, both model towers, the rule scorer and all six checkpoints. After extraction, run `uv run --no-project python play.py Silent 131303000 --model strict41`. The `--no-graph` option removes graph offsets at inference only.
