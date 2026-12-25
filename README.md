# SpireJoy · Scratch 26

SpireJoy studies whether a policy can learn satisfying deck construction and combat through self-play in *Slay the Spire 2*. Scratch 26 trains a shared two-tower Transformer from random initialization. It uses public game observations, a static content table and a directed card graph. No pretrained policy weights, teacher trajectories or human choices enter training.

**Research checkpoint.** The agent learned to survive early fights. Neither hero won a full A10 run. The second training stage therefore received no positive victory feedback. This experiment cannot establish the benefit of adding victory after pretraining.

[Design](spirejoy/GRAPH26_PLAN.md) · [Results and card picks](spirejoy/GRAPH26.md) · [Metrics](spirejoy/results/graph26.json) · [Initialization and graph checks](spirejoy/results/graph26-audit.json)

## Architecture

```text
RUN      [hero, A10, act, floor, HP, gold] [boss] [map] [relic] [potion] ...
BUILD    [deck A ×2] [deck B+] [offer A] [offer B+] [offer C] [skip] ...
COMBAT   [enemy] [power] [hand A] [hand B+] [pile] [play A → enemy] [end turn] ...

      ID + category + section + numerical MLP (including 48 static features)
                     [x₀] [x₁] [x₂] ... [xₙ]  width 32
                                 │
                   Shared Transformer block 1
                   U = RMSNorm(X)
                   Q = U Wq    K = U Wk    V = U Wv
                   Y = X + SelfAttention(Q, K, V)   2 heads × 16
                   X′ = Y + SwiGLU(RMSNorm(Y))      32 → 80 → 32
                         ┌───────┴─────────┐
           Build Transformer 2B      Combat Transformer 2C
           self-attention + FFN      self-attention + FFN
                    RMSNorm                   RMSNorm
                       │                         │
         SiLU(option + state + kind)    SiLU(option + state + kind)
                  Linear 32 → 1               Linear 32 → 1
                       │                         │
[ordered deck] → 10 graph fields                 │
[offer]        → w · fields ──→ + (draft only)   │
                       │                         │
             softmax over legal actions on the active tower
                                 │
      terminal fight logs → fixed ScratchJoy → J     full victory → W
                     pretrain J    |    fine-tune (W + J) / 2
                        paired returns → clipped PPO
```

Ironclad and Silent share 209,820 trainable parameters. The initial build and combat blocks start with identical random values and update separately. Each card offer receives ten graph features derived from the current ordered deck, missing support and coverage. The common graph projection starts at zero. The simulator uses version 0.111.0 and the card graph describes 0.115.0. Unmapped cards receive zero graph input.

## Independent reward model

[ScratchJoy](spirejoy/joyrm/scratch26.py) scores all observed battles once at episode end, including the last battle on a loss. It reads the first eight turns of each encounter. Evidence comes from attributed damage and absorbed incoming damage. Each input is capped at one. Encounters with no attributed damage score zero.

~~~text
B = peak attributed damage in one turn / 60
C = most distinct productive transfer edges in adjacent turns / 3
F = productive extra draws, deduplicated by instance per turn / 4
E = distinct instances with multiple productive plays / 4
J = mean over encounters of (.35 B + .30 C + .20 F + .15 E)

Stage 1     J
Stage 2     (full-run win + J) / 2
~~~

This rule is an unvalidated proxy for enjoyment. Card identities receive no individual bonus. The scorer has no reward for graph agreement, skipping, deck size, remaining health or floors cleared.

## Training and results

Each arm runs 32 batches of 32 trajectories. A batch covers eight new starts per hero with two self-play streams at each start. The policy uses paired differences in terminal return and clipped PPO, with weights of 0.30 for drafts, 0.15 for other build actions and 0.55 for combat. The two-stage arm changes its reward after 512 games and retains its network and optimizer state. The other arms use a fixed objective for all 1,024 games.

Evaluation samples actions on 1,000 new openings per hero with matched random streams. The win-only arm received no informative pairs, so its exported actors remained byte-identical to initialization. Both share one evaluation. J is the mean rule score per start.

| Training | Ironclad mean floor | Ironclad J | Silent mean floor | Silent J | Full wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Win only / initial | 1.939 | 0.1495 | 1.624 | 0.1546 | 0 / 2,000 |
| Joy only at midpoint | 5.240 | 0.2132 | 5.402 | 0.2381 | 0 / 2,000 |
| Joint throughout | 4.195 | 0.2165 | 4.208 | 0.2313 | 0 / 2,000 |
| Two stages | 4.905 | 0.2358 | 5.447 | 0.2585 | 0 / 2,000 |

The highlight fraction among wins is undefined. Ironclad's rule score rose after the midpoint while progress fell, and three evaluation runs reached the battle turn cap. All counted as non-wins. Most of the rule increase came from repeat plays. Removing graph input changed draft records for 18 of 256 paired starts, with no reliable progress gain. All nine nonzero graph coefficients were negative. The study uses a single random initialization.

[Policy](spirejoy/g26_model.py) · [Self-play](spirejoy/g26_play.py) · [PPO](spirejoy/g26_train.py) · [Evaluation](spirejoy/g26_eval.py) · [Graph ablation](spirejoy/g26_audit.py)

## Local replay

The local Apple Silicon package contains standalone inference, the fixed scorer, initial and trained actors, and the aggregate report. After extracting the archive, restore execute permission on the simulator if needed, then run

~~~sh
uv run --no-project python play.py Silent 116303000
uv run --no-project python play.py Ironclad 116303158 --model pre --no-graph
~~~

Use `--model two` for the final two-stage policy (default), `pre` for the midpoint, `joint` for the fixed mixed objective and `win` for the victory-only control. The package leaves the game assistant unchanged.

## Reproducing the study

The commands below require the local simulator build workspace with its event recorder and graph mapping, along with the game schema and static feature table. Git tracks source and aggregate results. Raw simulation traces and binaries stay local. Use a fresh output directory under `spirejoy/runs/g26` to avoid overwriting existing runs. From `spirejoy`, run

~~~sh
uv run --locked python g26_build.py
uv run --locked --with torch python g26_train.py two --arm two
uv run --locked --with torch python g26_train.py joint --arm joint
uv run --locked --with torch python g26_train.py win --arm win
uv run --locked python g26_eval.py 4 initial pre two joint
uv run --locked --with torch python g26_audit.py
uv run --locked python g26_release.py
~~~

When the win-only policy differs from initialization, also evaluate `win` before running the audit.
