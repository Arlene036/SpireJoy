# SpireJoy · Scratch 42

A shared Transformer and two specialized policy blocks play simulated A10 runs for Ironclad and Silent. A separate rule model evaluates the run at the end. The actor starts from random weights and learns from self-play. The default checkpoint is `strict42`.

**Research status.** The strict two-stage policy cleared Act I on 1 of 2,000 starts. Joint practice raised this count to 55, compared with 14 for standard practice and 26 for combat-only practice. No actor cleared Act II or won a full run from the start. Joyful wins per victory are undefined. The joint actor skipped none of 10,591 observed reward menus. This is an experimental model and has not been deployed.

[Full study and per-card results](spirejoy/GRAPH42.md) · [Protocol](spirejoy/GRAPH42_PLAN.md) · [Paired results](spirejoy/results/graph42.json) · [Weight checks and fixed menus](spirejoy/results/graph42-fixed.json) · [Combat transfer](spirejoy/results/graph42-challenge.json)

## Architecture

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

 TRAINING ONLY     Observed battle events -> Rule-based JoyRM -> J
                   Stage 1      0.5 J
                   Stage 2      0.5 (J + full victory)
                   PPO          Paired runs + all actions at sampled menus
                   Ablations    Local combat practice and progress bonuses
~~~

The same actor handles both heroes. Each decision uses a shared block and one specialized block. Each token combines categorical embeddings, section, numeric state and static features. The [initialization check](spirejoy/g42_fixed.py) reconstructs the 209,810 trainable parameters from seed 401729 and verifies every starting tensor. No policy, critic or teacher weights come from a pretrained agent. No player actions, ratings or video frames are used for training.

The [graph](spirejoy/knowledge/README.md) adds a fixed residual of $1.2e_1 + 0.8e_5$ at reward menus using existing cards, acquisition order and candidates. Unknown mappings default to zero. The graph uses 0.115.0 data with a 0.111.0 simulator, so coverage is incomplete. This explicit prior can affect the randomly initialized policy as well. There is no reward for individual cards, graph agreement, skipping, deck size or remaining HP.

## Training

The [rule scorer](spirejoy/joyrm/settled30.py) averages over all fights, including the last fight on a loss. It measures burst, resource links, productive extra draws and repeated use. The scalar is an engineering proxy. No human calibration is implied.

$$
J=\operatorname{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b)
$$

* **Stage 1** trains for 2,048 games with $0.5J$. The victory bit is erased from both main paths and all counterfactual outcomes.
* **Stage 2** continues for 4,096 games with $0.5(J+W)$ and the same optimizer state. Only a full clear sets $W=1$. Both stages use paired clipped PPO and evaluate every legal action at sampled reward menus. There is no critic. Neither stage observed a full victory.
* **Controls** start from the same random initialization or the same practice checkpoint. Practice adds capped progress, combat forks and repeated hard fights. The extra training arms use six resampled attempts per fixed first boss and two Act II continuations per hero per batch. Only the suffix contributes to the latter loss. The combat-only arm freezes the shared encoder and build tower. See [objectives and parameter filters](spirejoy/g42_train.py).

## Evaluation

Each model plays the same 1,000 unseen openings per hero at temperature 1. Each run starts at floor one without search or retries. Interrupted evaluation files were checked against the actor hashes and expected openings, spot-replayed and completed offline. The win-only continuation reuses results only when model hashes match and 20 replays agree. Additional practice consumes extra simulator interactions.

| Checkpoint | Wins | Act-I-clears | Act-II-clears | Mean-floor | Mean-J | Skips |
| --- | --- | --- | --- | --- | --- | --- |
| random42 | 0.0% (0/2000) | 0 | 0 | 1.80 | 0.0828 | 25.1% (387/1539) |
| joy42 | 0.0% (0/2000) | 0 | 0 | 5.89 | 0.1418 | 13.6% (939/6882) |
| strict42 | 0.0% (0/2000) | 1 | 0 | 6.25 | 0.1707 | 0.2% (15/7031) |
| parent42 | 0.0% (0/2000) | 17 | 0 | 8.22 | 0.1871 | 0.030% (3/10056) |
| win42 | 0.0% (0/2000) | 17 | 0 | 8.22 | 0.1871 | 0.030% (3/10056) |
| base42 | 0.0% (0/2000) | 14 | 0 | 8.15 | 0.1934 | 0.0% (0/9785) |
| joint42 | 0.0% (0/2000) | 55 | 0 | 9.77 | 0.1959 | 0.0% (0/10591) |
| combat42 | 0.0% (0/2000) | 26 | 0 | 8.23 | 0.1859 | 0.010% (1/10001) |

The [independent event checks](spirejoy/results/graph42-receipts.json) follow actual energy spending and effective outcomes. [Card-level evidence](spirejoy/results/graph42-cards.json) tracks delayed triggers separately from draft rates. [Cross-stream comparisons](spirejoy/results/graph42-signal.json) test how well a draft advantage measured on one trajectory holds up on three others. The [per-menu derivative check](spirejoy/results/graph42-feedback-scale.json) measures how little policy gradient reaches a rare action even when all four continuations favor it over the top pick. These diagnostics are excluded from optimization.

[Inference checks](spirejoy/results/graph42-probe.json) separately disable or quadruple the graph and increase draft temperature to 1.5 on 200 paired starts per hero and model. They do not modify training or the live game.

## Reproduction

Run from `spirejoy/` with the locked local simulator builds, matching schema, static content and fixed-menu panel. Game files, run logs and the Apple Silicon binary are excluded from the repository. The code checks the hashes of the original builds and starting weights. The following commands assume the required local inputs exist and the destination for each training run is empty.

~~~sh
# Recreate missing self-play controls and Adam state
uv run --locked --with torch python g40_fresh.py fresh 6
uv run --locked --with torch python g40_fresh.py victory 6
uv run --locked --with torch python g41_resume.py 6
for arm in shared hold; do
  uv run --locked --with torch python g41_train.py "$arm" 4
done

# Train matched continuation arms
uv run --locked python g42_bank.py 9
for arm in win base joint combat; do
  uv run --locked --with torch python g42_train.py "$arm" 3
done
uv run --locked --with torch python g42_export.py
uv run --locked python g42_eval.py 3 random42 joy42 strict42 parent42 win42 base42 joint42 combat42
uv run --locked --with torch python g42_report.py
uv run --locked --with torch python g42_fixed.py
uv run --locked python g42_signal.py
uv run --locked python g42_probe.py 3
uv run --locked --with torch python g42_feedback.py
uv run --locked python g42_challenge.py 3
uv run --locked python g42_receipts.py 3
uv run --locked python g42_release.py
~~~

The local kit contains all eight checkpoints, model tensors, a CPU runner and a standalone terminal scorer. After extraction, use `uv run --no-project python play.py Silent 132303000 --model strict42`. Use `--model joy42` for pretraining alone or `--model joint42` for the assisted joint experiment. Use `--no-graph` to switch off the inference prior. The package runs offline and leaves the game advisor untouched.
