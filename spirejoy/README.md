# SpireJoy V8-Fork · Reproduction

[Current model card](../README.md) · [Chinese experiment report](V8_FORK_RESULTS.md) · [Network](v8_model.py) · [Sampler](examples/v8_fork.rs) · [Trainer](v8_fork_train.py) · [Matched replay](v8_fork_replay.py)

## Local setup

Use the v0.111.0 Instinct all-character policy with the default simulator build. Leave `STS2_E2E_GAME_VERSION` unset. The commands run on CPU. Keep simulator files, checkpoints and raw trajectories local. Start at the repository root.

```bash
rustup toolchain install 1.99.1 --profile minimal
uv run --no-project scripts/fetch_weights.py --net allchar
cd spirejoy
cp ../sts2-pycli/data/e2e/allchar_e2e_d11000_ema0999.e2ew net.e2ew
cargo +1.99.1 build --release --locked --example v8_rollout --example v8_fork --example v8_late
uv sync --locked
uv run --locked --with torch python -m pytest -q test_v8.py test_v8_fork.py
```

## Parent checkpoint

The fork experiment needs both trainable weights and Adam state in `runs/v8b/joint.pt` and the matching Rust policy exports `build.e2ew` and `combat.e2ew`. Skip this section if all three already exist. The initialization uses 12 separate value-calibration starts and 16 complete PPO starts per character. The critic heads fit simulator outcomes on detached features. The joint policy takes two steps on the PPO panel.

```bash
uv run --locked python v8_collect.py warm warm2 train train2 --jobs 6
uv run --locked --with torch python -u v8_train.py
```

## Train and evaluate V8-Fork

```bash
uv run --locked python -u v8_fork.py sample --jobs 8
uv run --locked --with torch python -u v8_fork_train.py practice
uv run --locked --with torch python -u v8_fork_train.py fit
uv run --locked --with torch python -u v8_fork_train.py balance
uv run --locked python -u v8_fork.py instinct parent ppo_only fork balanced --jobs 8
uv run --locked python -u v8_fork_audit.py --jobs 6
uv run --locked python -u v8_late.py --jobs 12
uv run --locked --with torch python -u v8_late_train.py
uv run --locked python -u v8_fork.py extended --jobs 10
uv run --locked --with torch python -u v8_fork_eval.py
```

The collector resumes completed files under matching policy, binary, schedule and repeat hashes. Use a clean output directory when changing a protocol. Floating-point differences can change simulated decisions across platforms. The simulator and PyTorch learner must agree on all legal classes. The maximum logit error tolerance is 0.003. A difference in the winning class on sampled suffixes is accepted only when both score gaps are at most 0.0001. The sampler's original action and distribution remain authoritative. Root replay requires exact agreement on the top class.

The trained checkpoint is **runs/v8fork/joint.pt**. Use the matching build and combat exports together. For example, run one greedy game on a fresh start with the following command.

```bash
target/release/examples/v8_rollout runs/v8fork/build.e2ew runs/v8fork/combat.e2ew Silent 88240001 greedy > runs/v8fork/example.json
```

## Experimental unit

- [The schedule](v8_fork.py) reserves 16 starts per character. Every fourth start belongs to validation across both characters and all sibling continuations. The remaining 12 starts supply training data. The new evaluation uses 48 disjoint starts per character for each policy.
- Before the first decision, the sampler draws one reward-menu index from the first five in each act. It visits that index only if reached. For every legal action class, including skip when available, clone the entire simulator state and token cache. Execute that action once. Then sample the parent policy to victory or defeat, including combat, pathing and later build choices. Siblings in a repeat start with matched policy random streams. Two repeats vary policy randomness while holding the underlying game start fixed. A diverging path can consume randomness differently.
- [The verifier](v8_fork_data.py) checks the complete action-by-repeat grid, suffix step counts, terminal status and menu schedule. The unforced parent trajectory progresses independently. A fork root never contributes a forced action to PPO.
- For each character the first three training starts supply one preassigned act each for full PPO trajectories. All siblings from the first repeat at those menus contribute their autonomous suffixes. All training menus can contribute a ranking target. Validation stays outside both updates.

## Learning objective

The sole environment reward is one for victory and zero otherwise. Build GAE connects out-of-combat decisions. Combat GAE bootstraps at the next build value. The discount is one and the GAE factors are 0.97 and 0.95. Normalize advantages within character and tower. Each of the four groups receives one quarter of the loss. The joint objective uses clipped PPO with a 0.2 clip, half the mean squared value error and a 0.002 normalized entropy bonus. A single legal action contributes only value loss.

Both treatments share the parent, first PPO step, Adam state and accumulated second PPO gradient. V8-Fork adds 0.2 times the within-menu pairwise logistic loss to the second update. A pair requires two wins for one action and two losses for another. Average over pairs in each informative menu, then menus per character, then both characters. There is no ranking gradient for ambiguous comparisons. Clip global gradient norm to 0.5 after combining terms. Adam uses a learning rate of 0.00003 and epsilon 0.00001.

Fork-N is a post-hoc gradient sensitivity check. Its second step scales the weighted rank gradient to have at most the norm of the PPO gradient before summing them. Its coefficient uses training gradients only. The extra checkpoint lives at **runs/v8fork/balanced.pt**, with **balanced_build.e2ew** and **balanced_combat.e2ew** as the two inference files. The original V8-Fork checkpoint remains fixed.

Fork-L checks the coverage gap exposed by the audit. For each parent start, select one reward menu uniformly over all reached positions after the fifth within any act. Only visit counts, role and start enter this sampling rule. Replaying with [the additional sampler](examples/v8_late.rs) has to reproduce the parent visit counts and terminal status. This is a retrospective training sampler. Neither the selected positions nor future counts enter the policy. Each additional menu has the same equal budget per action. [Fork-L training](v8_late_train.py) restores the common PPO step and adds ranking on the combined training menus with the original 0.2 coefficient. It does not train PPO on extra suffixes. The checkpoint is **runs/v8fork/extended.pt**. Its exports are **extended_build.e2ew** and **extended_combat.e2ew**. Both Fork-L and Fork-N are exploratory checks on the same evaluation starts.

There are no human labels, hand-picked training cases, card bonuses, HP incentives, deck-size targets, skip bonuses or highlight rewards. The network uses its native 48 content-prior features. Separate mechanism annotations from another build remain offline. All named probes run after training. [Evaluation](v8_fork_eval.py) writes [aggregates](results/v8-fork.json) and [offer counts](results/v8-fork.csv). Each policy plays its own games. A separate replay fixes the menus visited by V8-Fork and compares all six policies with identical public inputs.


The [coverage audit](v8_fork_audit.py) replays every parent trajectory with zero forced children and checks the recorded full root observations, chosen actions, logits, terminal outcomes and visit counts. It tabulates all reachable reward menus, those eligible under the first-five rule and those actually sampled. For each card it computes the probability of being offered at least once as one minus the product of within-act miss probabilities. Summing these probabilities yields the expected number of distinct cards under a proposed menu schedule. [Coverage results](results/v8-fork-coverage.json) are descriptive and cannot change the policies.
