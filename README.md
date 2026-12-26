# SpireJoy · Scratch 51

A shared A10 Transformer for Ironclad and Silent with two training stages, directed graph features and a separate terminal reward model. The main policy starts from fresh random weights. Neither champion checkpoints nor human decisions enter training. No change to the live advisor.

**The fresh policy did not finish a run.** The win term was zero in all 2,048 second-stage episodes and all 2,046 draft continuations. The second stage therefore had the same advantages as continued joy training. The fraction of wins that were highlights is undefined. J is a rule score, with no human validation of the reported outcomes.

[Research report and card tables](spirejoy/GRAPH51.md) · [Training and results](spirejoy/results/graph51.json) · [Graph tests](spirejoy/results/graph51-graph.json) · [Skip test](spirejoy/results/graph51-skip.json) · [Combat validation](spirejoy/results/graph51-audit.json)

## Architecture

~~~text
PUBLIC INPUTS    One bracket represents one token. Entity lists vary by state.
  Build  [run + hero] [boss] [map] [deck A ×2] [deck B+] [relic] [potion]
         [take C+] [take D] [take E] [skip]
  Fight  [run + hero] [enemy] [power] [hand A] [pile] [play B] [end turn]
  Choice [combat state ...] [discard A] [discard B+] [discard C]

           ID + type + section + pools + numeric MLP
           32 categorical fields, 210 numeric incl. 48 static
                     [x0] [x1] [x2] ... [xn]   width 32
                                 |
                  Shared Transformer block 1
                      +----------+-------------+
                      |                        |
                Build block 2B         Combat block 2C
                       |                       |
           [option i, h0, kind]       [option i, h0, kind]
                   MLP → bᵢ                 MLP → cᵢ
                       |                       |
  KG [deck order + offer] → 10 fields          |
         fixed projection → gᵢ                 |
                       |                       |
                  bᵢ + gᵢ*                    cᵢ
                 legal softmax            legal softmax
                 build action          play / secondary choice

  * Card rewards only. KG never changes the terminal reward.
  Each block     U = RMSNorm(X)                 2 heads × 16
                 Q = U Wq, K = U Wk, V = U Wv
                 Y = X + SelfAttention(Q,K,V)
                 H = Y + SwiGLU(RMSNorm(Y))      32 → 80 → 32

  Training only  Final event log → independent rule model → J
                 Stage 1  0.5 J          Stage 2  0.5 (J + W)
                 Paired advantages → clipped PPO for both towers
~~~

[Training](spirejoy/g51_fresh.py) uses 209,810 parameters and a fixed projection of ten [graph fields](spirejoy/knowledge/README.md). The graph targets v0.115.0 and the simulator uses v0.111.0. Graph agreement, named cards, skipped rewards, deck size and remaining health earn no points.

[JoyRM](spirejoy/joyrm/settled30.py) evaluates the completed event log, including a final losing fight. Each battle measures peak effective damage B, realized resource chains C, productive extra draws F and supported reuse E. Each component is capped at one.

$$
J=\operatorname{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b)
$$

Both arms start at seed 511203 and play 4,096 episodes each. Both use two independent trajectories per opening and sweep all legal options on sampled draft menus. The number of additional continuations varies with the trajectory. The two-stage arm keeps Adam state across 64 batches per stage. The win-only control made zero gradient updates. Combat temperature is 1 in training and 0.45 in the matched evaluation.

## Evaluation

Each row uses the same 1,000 held-out openings per character. Act columns count clears. Mean J includes losses. Only the final two configurations in the table use online simulation.

| Policy | Character | Act-I | Act-II | Full-wins | Mean-J | Skips/offers |
| --- | --- | --- | --- | --- | --- | --- |
| victory51 | Ironclad | 0 | 0 | 0 | 0.0856 | 229/943 |
| victory51 | Silent | 0 | 0 | 0 | 0.0794 | 182/683 |
| pre51 | Ironclad | 0 | 0 | 0 | 0.1269 | 306/3538 |
| pre51 | Silent | 0 | 0 | 0 | 0.1541 | 307/3440 |
| two51 | Ironclad | 0 | 0 | 0 | 0.1467 | 3/3780 |
| two51 | Silent | 0 | 0 | 0 | 0.1757 | 7/3545 |
| ref51 | Ironclad | 107 | 1 | 0 | 0.2131 | 251/6501 |
| ref51 | Silent | 28 | 0 | 0 | 0.2499 | 155/5629 |
| limited51 | Ironclad | 100 | 0 | 0 | 0.2162 | 304/6556 |
| limited51 | Silent | 41 | 0 | 0 | 0.2588 | 152/5775 |
| free51 | Ironclad | 28 | 0 | 0 | 0.1841 | 190/5434 |
| free51 | Silent | 7 | 0 | 0 | 0.2224 | 93/4895 |
| cold51 | Ironclad | 36 | 0 | 0 | 0.195 | 236/6009 |
| cold51 | Silent | 20 | 1 | 0 | 0.2453 | 115/5636 |
| plan51 | Ironclad | 268 | 6 | 0 | 0.2504 | 357/8564 |
| plan51 | Silent | 165 | 3 | 0 | 0.3082 | 216/7799 |
| freeplan51 | Ironclad | 248 | 9 | 0 | 0.253 | 351/8488 |
| freeplan51 | Silent | 154 | 1 | 0 | 0.3087 | 189/7695 |

Turning off the graph at inference changed draft choices in 268 of 2,000 two-stage runs. Quadrupling its default coefficients changed 695. Neither intervention cleared Act I. The final policy skipped only 10 of 7,325 offers. In 26 of 499 sampled menus, skipping outscored every card on each of three paired continuations. The policy skipped none of those menus.

## Auxiliary combat study

The [auxiliary experiment](spirejoy/g51_train.py) uses a separate progress-trained self-play reference. Its two-tower network shares one block and adds a learned graph projection to draft tokens before the build block. A centered draft loss uses matched simulator outcomes. A combat cross-entropy loss fits outcomes of one-turn trials at each legal menu, including secondary choices. The two losses have equal weight. The independent head replaces combat scores. Its bounded alternative adds at most two points per option. The assisted variants resample hidden draw order and random streams, try each legal action class and replan after the current action. Their results include the cost and benefit of simulator access.

## Reproduction

Use the matching local engine build trees, game data and [self-play prerequisites](spirejoy/GRAPH50_SETUP.md) for the auxiliary study. Run from `spirejoy/` with empty experiment outputs. The two fresh training commands require the scratch30 simulator but no previously trained policies. The full comparison includes separate self-play references.

~~~sh
uv run --locked --with torch python g51_fresh.py fresh 3
uv run --locked --with torch python g51_fresh.py victory 3
uv run --locked python g50_search.py
uv run --locked python g50_bank.py 9 train panel
uv run --locked python g50_extend.py build
uv run --locked python g50_extend.py 8
uv run --locked python g50_branch.py
uv run --locked python g50_data.py 8
uv run --locked python g51_runner.py
uv run --locked python g51_infer.py
uv run --locked python g51_clean.py 4 pre51 two51 victory51
uv run --locked python g51_graph.py 4
uv run --locked python g51_skip.py 5
uv run --locked python g51_bank.py 8 train panel
uv run --locked --with torch python g51_train.py
uv run --locked --with torch python g51_extra.py
uv run --locked --with torch python g51_audit.py
uv run --locked python g51_eval.py 9 win51 strict51 ref51 plan51 mainplan51 free51 limited51 primary51 combat51 blind51 heavy51
uv run --locked python g51_more.py 9
uv run --locked python g51_report.py
uv run --locked python g51_release.py
~~~

The local Apple Silicon kit is written to `spirejoy/runs/g51/Scratch51.zip`. Extract it and follow `START.md`. The default is the strict two-stage policy `two51`. Packaging checks one opening per character for every configuration. Code and aggregate metrics are published. Weights, raw episodes and binaries stay local.
