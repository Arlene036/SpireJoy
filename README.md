# SpireJoy · Terminal reward pilot

A joint Transformer plays solo A10 Ironclad and Silent. A deterministic scorer reads the two Act III boss fights after the run ends. The policy learns through PPO and comparisons of alternative choices from the same state. Only simulator trajectories train the policy. [First-person play reports](https://github.com/Arlene036/SpireJoy/blob/6f287a5/spirejoy/preferences/INDEX.md) informed the choice of signals. All preference weights are fixed by design.

[Chinese report and pick rates](spirejoy/VECTOR_PILOT.md) · [Scorer](spirejoy/experience_vector.py) · [Run the pilot](spirejoy/vector_pilot.py) · [Evaluation](spirejoy/vector_report.py) · [Aggregate results](spirejoy/results/vector-pilot.json)

## Paired evaluation

Both arms started from V8-B, used the same simulations and took one joint optimizer step. Evaluation used the same 48 development seeds per character, with greedy actions and no forced choices. Each high score is a win above or at a character-specific threshold set at the 75th percentile of winning scores in a separate V8-B calibration panel. This measures the rule’s own preferences. Human enjoyment remains unmeasured.

| Character | Training objective | Wins | High scores / wins | High scores / starts | Mean score on wins | Cards per win |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Binary outcome | 39/48 | 16/39 | 16/48 | 0.509 | 33.95 |
| Ironclad | Terminal rules | 39/48 | 18/39 | 18/48 | 0.524 | 33.79 |
| Silent | Binary outcome | 37/48 | 16/37 | 16/48 | 0.465 | 36.68 |
| Silent | Terminal rules | 37/48 | 15/37 | 15/48 | 0.457 | 36.49 |

The paired 95% bootstrap intervals for the change in mean terminal reward include zero for both characters. The two models chose differently on 9 of 2,054 fixed historical draft menus. Only two of 170 comparisons where both options won all four repeats cleared the ranking filter. For Silent, only 62% of enemy HP loss on average could be traced to individual plays in the rule arm's wins. The pilot cannot establish an improvement in player experience.

## Terminal reward

Every intermediate reward is zero. Let W be the win indicator and S the score for a win. The binary control receives W. The rule arm receives W × (0.2 + 0.8 S). The win and score-times-win critics predict returns for training. The scoring rule has no trainable parameters.

Each boss yields five normalized signals. B measures peak turn and hit damage, C measures damage linked through multiple cards, U measures productive redraws of a specific instance, A measures linked damage in the first two turns and F measures linked damage sustained across consecutive turns. Each signal combines 65% of its higher fight score with 35% of its lower score.

```text
G = 0.65 max(B,C,U) + 0.35 [1 − (1−B)(1−C)(1−U)]
S = 0.50 G + 0.50 (0.10 B + 0.20 C + 0.40 U + 0.10 A + 0.20 F)
```

The scorer ignores named cards, pick frequencies, remaining player HP, deck size, skips and raw action counts. The policy can still see public information such as HP. Neither action labels from human games nor a learned preference model enter training.

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         Public-state Transformer · 5.91M parameters

 BUILD    [Run] [Boss] [Deck A ×2] [Deck B+] [Relic] [Potion] [Map] ...
          [Offer A] [Offer B] [Offer C] [Skip]

 COMBAT   [Run] [Player] [Enemy 1] [Hand A] [Hand B] [Pile C] [Power] ...
          [Play A → Enemy 1] [Play B] [End turn]

                One token at a time, same embedding weights
        ┌─────────────────────────┐     ┌──────────────────────────────┐
        │ ID, category, section   │     │ 210 numeric + 48 prior slots │
        │ embedding lookup        │     │ symlog → 512 → SiLU → 256    │
        └───────────────┬─────────┘     └───────────┬──────────────────┘
                        └──────────── add ──────────┘
                                       │
                              [x₀] [x₁] ... [xₙ]
                               256 values each
                                       │
             ┌──── Shared Transformer block, repeated 3 times ────┐
             │  U = RMSNorm(X)                                   │
             │  Q = U Wq          K = U Wk          V = U Wv     │
             │  Y = X + SelfAttention(Q,K,V)       4 heads × 64  │
             │  Z = Y + SwiGLU(RMSNorm(Y))       256 → 704 → 256 │
             └─────────────────────────┬─────────────────────────┘
                                       │
                           Route by decision type
                   ┌───────────────────┴──────────────────┐
             BUILD TOWER                            COMBAT TOWER
          Block 4B → RMSNorm                     Block 4C → RMSNorm
              │        │                             │        │
          [options] [state]                      [options] [state]
              │        ├──────────┐                  │        ├──────────┐
         Policy B ◄────┤          │             Policy C ◄────┤          │
              │     V_W(B)     V_J(B)            │     V_W(C)     V_J(C)
           π_build      │          │              π_combat     │          │
         PPO + fork     └── MSE ───┘                PPO        └── MSE ───┘
           entropy                                 entropy
```

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected score times win. Only the policy heads are needed at inference.

## Reproduction

Use the [local setup and V8-B parent instructions](spirejoy/README.md#local-setup) with the v0.111.0 simulator. Run these commands in `spirejoy` with fresh output directories. The two trainers share a single collection of 16 starts and 764 continuations.

```sh
uv run --locked python vector_pilot.py collect --jobs 4
uv run --locked --with torch python vector_pilot.py train --control
uv run --locked --with torch python vector_pilot.py train
uv run --locked python vector_pilot.py eval --control --jobs 4
uv run --locked python vector_pilot.py eval --jobs 4
uv run --locked --with torch python -m pytest -q test_experience_vector.py test_video_rules.py
```

The full comparison also uses the [calibration, parent and historical menu fixtures](spirejoy/README.md#run-the-four-update-diagnostic). The published pilot reused cached training, parent and calibration logs. The results record the executable and policy digests. Both new arms used the same evaluation binary. Keep raw trajectories and weights local.

```sh
uv run --locked --with torch python vector_report.py --menus
uv run --locked python vector_report.py > runs/vector/report.json
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
