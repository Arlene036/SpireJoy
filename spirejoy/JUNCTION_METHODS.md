# Junction · Comparing actions at the same reward screen

[Results in Chinese](JUNCTION.md) · [Policy architecture](../README.md#architecture) · [Terminal scorer](weave_reward.py) · [Comparison loss](junction_loss.py) · [Training](junction_fit.py)

## Human gameplay evidence

In [CS青木’s A10 Ironclad run at 34:54](https://www.bilibili.com/video/BV1fgG96EECM/?t=2094), the enemy health display reads 128/212 at the handover. Block feedback and several 3s follow. By about 34:55 the display reads 119/212 while the player is still at 83/92. The next turn begins around 34:56. This was a visual review of a silent excerpt from 34:30 to 36:20. The frames can establish the order and the health changes. They cannot establish which effect caused each hit or whether the player enjoyed it.

The sequence suggests a limitation of measuring most productive chains before the first enemy action. A build can keep converting resources into damage during enemy actions. I checked how much of that possibility our logs can support. I kept the [scoring definitions](WEAVE_METHODS.md#which-damage-qualifies) unchanged to isolate the effect of comparing choices. Previous [observations](RELAY_VIDEO.md) cover delayed output, resource timing and multi-card interaction. No video, comment, community choice, named-card target, annotation or inferred preference becomes a training example. This is reinforcement learning with a human-informed rule, with synthetic comparisons derived from simulator outcomes. There is no trained reward network.

## Reward and experiment

[One terminal payment](../README.md#terminal-score) is computed after a complete rollout. Both heroes share one policy. $W$ is a binary victory indicator. The seven battle measures, three calibrated styles and cross-turn evidence produce $Q$, within-turn reuse $V$ and active reuse $U$. The rule arm uses

$$
R = W\left[0.04+0.96\left(0.5Q^3+0.5\max(V,U)\right)\right].
$$

All losses pay zero. A win pays between 0.04 and 1. A given hit can enter several dimensions, so a high score is a design hypothesis. Deck size, skipping, player health and card identities have no payout. Equality of physical instances is used only to track transfers and reuse. There is no extra credit for a specific archetype. The high-score threshold is kept outside training. The underlying continuous score overlaps $Q$, so a high-score win cannot independently verify human satisfaction.

The design crosses two terminal returns with the presence of a within-menu loss. All four arms use the same 256 natural simulator trajectories sampled by the same starting policy, the same state features, temperatures and three full-batch Adam updates. The matched control for Junction is Victory. We also report Instinct for external context.

| Payout | Natural trajectories only | Natural trajectories and menu comparisons |
| --- | --- | --- |
| $W$ | binary | victory |
| $R$ | weave | junction |

### Collecting comparisons

[Menu selection](junction_collect.py) uses training openings only. Let $j$ be the zero-based opening position. The targeted act is $1+(j\bmod 3)$ and the one-based ordinal among multi-option rewards in that act is $1+(\lfloor j/3\rfloor\bmod 4)$. For each character and act, keep the first 12 trajectories reaching their designated menu. A trajectory produces at most one menu. This conditions on reaching a decision, especially in later acts. The selector sees no future outcome or card identity.

At each selected decision, clone the simulator state and run every legal option, including skip when present. For each option, execute the rest of the run to termination with the same starting policy. Both towers can adapt to the changed state. Within a replicate, every option starts with the same policy sampling stream and environment state. Actions can diverge, so the realized random events need not remain aligned.

[Audit](junction_data.py) checks the original unforced playthrough, compares decision tensors and hidden-state bytes, reconstructs action sampling and checks option indices, coverage and trajectory boundaries. Three streams per option produce training labels. A fourth stream has its own file and never enters fitting or step selection. These streams vary policy samples at fixed environment openings. They do not provide four independent environments per action. Forced branches never enter PPO. The learner receives the natural menu once for comparison and no additional copy of its prefix.

### Loss and interpretation

Let $r_{it}$ be the terminal payment for choosing option $i$ with continuation stream $t$. Define $d_t=r_{it}-r_{jt}$ and define a zero-over-zero term to be zero.

$$
p_{ij}=\frac12+\frac16\sum_{t=1}^{3}
\frac{d_t}{|d_t|+0.25(r_{it}+r_{jt})}.
$$

A tied pair has label 0.5. Any positive win against a loss contributes 0.9 for that replicate. For two wins the binary arm yields a tie, but differences in the rule can influence the other arm. This transform bounds the effect of one sampled result and remains invariant under common positive rescaling. It does not estimate a human probability.

For option $i$, $\delta_i=(z_{\theta i}-z_{0i})/2.5$ is the change in its raw policy logit divided by the behavior temperature. The pair prediction is the sigmoid of $\delta_i-\delta_j$. It measures movement relative to the original margin. A positive update for an option far behind can leave it well below the top choice. Equal outcomes discourage changing the original margin.

$$
L_{\rm menu}=\frac1{72}\sum_{s}
\frac1{\binom{n_s}{2}}\sum_{i<j}
{\rm BCE}\left(\sigma(\delta_i-\delta_j),p_{ij}\right),\qquad
L=L_{\rm PPO+KL}+0.20 L_{\rm menu}.
$$

Each state has the same total weight. The comparison gradients reach the build tower through the draft head. [Clipped PPO](loom_fit.py) trains both towers on all factual multi-option decisions. The shared first three layers stay frozen. No reward model, second policy or simulated alternative is queried at inference. A proposal outside a route's KL guard is interpolated halfway back toward the prior accepted parameters and rechecked. Repeated failure aborts the fit. The complete [optimization traces](results/junction.json) include KL, comparison losses, parameter changes and backtracking counts.

### First-step diagnosis

[The diagnostic](junction_gradient.py) recomputes the starting gradients for both build routes using the exact batch. The combat tower has separate trainable parameters and the lower three layers are frozen. We compare the norm and cosine of the PPO gradient and the comparison gradient including its 0.20 multiplier. On a disposable copy of the starting model, we evaluate the same menu BCE after a first Adam step with PPO only, comparisons only, both, and both at one tenth of the learning rates. The full proposal must match the actual first step when there was no backtracking. This checks local interference and step size. No diagnostic proposal is deployed or used for training.

[Export verification](junction_export.py) compares trained draft scores against complete exported models on all 72 menus. The loss is also broken down into comparisons favoring the parent favorite, favoring an alternative, tying, or involving only other options. A comparison is aligned when its score difference moves in the direction of its soft label. Moving slightly in that direction can leave the first choice unchanged. Each menu in this run had four options, so each of the 432 pairs has equal weight. This analysis is distinct from finding the strongest average challenger at each menu.

A post-fit diagnostic asks whether a change in confidence could explain most of the movement. Center the starting and learned logits within each menu, excluding padding. Flatten all remaining entries into $x$ and $y$. For $d=y-x$, estimate one common scale $1+(x^T d)/(x^T x)$ and report $(x^T d)^2/[(x^T x)(d^T d)]$, the fraction of squared logit change along the initial direction. The scale is fitted separately on training and development screens, with one weight per legal entry. This describes a change in margins. It neither changes logits at inference nor estimates a causal effect of temperature.

## What the tests establish

- **End to end.** All policies play the same 64 A10 development openings per character, with greedy legal actions. The training openings are disjoint. The 5,000 paired bootstrap draws keep the heroes together by opening. These intervals omit training variability and repeated use of this development set. The final panel of 1,000 per character remains separate.
- **Same states, new policy samples.** [Reserved checks](junction_diagnostics.py) reuse the training menus. For pairs winning together in at least one training stream and again in the fourth, compare the sign of the summed rule differences on joint wins against the fourth sign. Exclude exact ties. Report pair counts and an equal-menu average. Choosing a top option against these saved continuations tests one decision under the parent executor.
- **Large initial margins.** Average each option’s comparison labels against the others. The best challenger must strictly beat the original favorite on this mean. Break ties among challengers by option order. Report the fraction that close part of the original gap and the fraction that actually become the first choice. Check the direction of the fourth-stream outcome independently of the first three labels. The descriptive low-support cutoff of 5% uses the starting policy at sampling temperature 2.5. It has no effect on collection or loss.
- **Unseen menus.** Two no-fork policies each provide the first 16 development starts per hero. At the first eligible Act III menu, score each model's pick against the same saved endings under the host. Also [replay all options](junction_switch.py) wherever the matched fork arms make different first choices across all acts on those fixed paths. Both prefix and continuation use the host. The host's own option must reproduce the natural suffix. The comparison isolates the changed choice under that executor. It omits adaptation by a new executor, and several menus can belong to one opening. Keep the fixed and disagreement samples separate even if a menu occurs in both.
- **Enemy-phase coverage.** [A separate log check](junction_guard.py) requires an enemy action followed by an adjacent flash, actual enemy loss and an incoming packet with positive logged block in the same turn. A play, draw, potion or end action resets eligibility. Count repeat damage only for a flash key seen on at least two distinct turns within the fight. Exclude overkill and compute its share of effective enemy loss across both final fights in wins. The 10% check is descriptive. Multiple unrelated events can coincide, and valid counterattacks without this exact logging order will be missed. This test never changes a training label.

## Run locally

Start with the [local setup](README.md#local-setup), the [parent and matching observer builds](WEAVE_METHODS.md#reproduction) and their private simulator artifacts, including the greedy panels, saved menu inputs and Act III forks for binary and weave. From `spirejoy`, run the following. The last packaging step also expects the two written reports. The repository contains source and aggregate results. Local raw trajectories, videos and weights stay out of Git.

```sh
uv run --locked python junction_collect.py --build --jobs 6
uv run --locked python junction_data.py
uv run --locked --with torch python junction_fit.py
uv run --locked python junction_trial.py victory --jobs 4
uv run --locked python junction_trial.py junction --jobs 4
uv run --locked --with torch python junction_gradient.py
uv run --locked --with torch python junction_export.py
uv run --locked python junction_switch.py
uv run --locked --with torch python junction_diagnostics.py
uv run --locked --with torch python junction_views.py choices
uv run --locked --with torch python junction_views.py contexts
uv run --locked python junction_views.py report
cp runs/junction/report.json results/junction.json
uv run --locked python junction_views.py package
```

For local inference, extract `SpireJoy-Junction.zip` to `runs/junction/unpacked`. Use `victory` in place of `junction` in the folder name for the matched binary control. The `--full` flag prints the full trajectory. Without it, the compact report also uses the matching observer for qualified delayed contributions.

```sh
uv run --locked python junction_views.py play Silent 97070000 --folder runs/junction/unpacked/junction --full
uv run --locked python junction_views.py play Ironclad 97070000 --folder runs/junction/unpacked/victory
```

The offline pages are `forks.html` for action-level continuations, `choices.html` for fixed reward menus and `review.html` for full paired runs. They neither collect ratings nor send choices to the learner.
