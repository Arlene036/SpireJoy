# Weave · What counts as an active engine?

[Evaluation report](WEAVE.md) · [Event scorer](weave_reward.py) · [Training](weave_fit.py) · [Inference](weave_views.py)

## Evidence from players

In Xyue_owo's [Ironclad run](https://www.bilibili.com/video/BV1SKXgBCERc/?t=2104), two matching illustrations are visible at the right of the hand around 35:04. The screen shows a copy indicator and 24 around 35:06, then 33 around 35:08. These frames are consistent with several ways of getting repeated damage. They do not establish which individual card returned to hand. I reviewed a silent excerpt from 33:40 to 35:30. The video title says N1. It is useful as an example of an experience and has no role in measuring A10 success.

The [Silent run at 45:11](https://www.bilibili.com/video/BV1yNNGzKEFC/?t=2711) shows a large delayed loss. The [Ironclad run at 11:16](https://www.bilibili.com/video/BV1YwYt6HEiA/?t=676) illustrates timing decisions with a relic. [Observation notes](RELAY_VIDEO.md) distinguish visible events from hypotheses. No public gameplay, comments, likes, ratings or player actions become training rows. No clips are redistributed. This is rule-guided PPO informed by qualitative player research. There is no learned reward network or direct human preference loss.

## One terminal return

The two characters share a Transformer policy. The [architecture and objective](../README.md#architecture) show the individual tokens, state and option queries, active tower and readouts. Self-attention uses only public state. No reward information, simulation branches or future draw order enter the policy. Training uses an on-policy full batch, with one scalar at the end of each run.

Let $W$ be a win indicator. $Q$ measures overall quality through burst, cycling, conversion and synergy. $V$ counts effective output linked to a physical card that contributed, was drawn again through an extra draw, and contributed again within one turn. [Existing definitions](loom_reward.py) and [calibrations](../README.md#terminal-score) stay fixed.

For each final boss $i$, $N_i$ is total effective enemy life lost. $a_i$ sums eligible damage where a repeated transfer contributed. Each impact has a single budget. The stronger fight has weight 0.65 and the other 0.35.

$$
U_{\mathrm{active},i} = \sqrt{a_i / N_i},\qquad
U_{\mathrm{active}} = 0.65 \max_i U_{\mathrm{active},i} + 0.35 \min_i U_{\mathrm{active},i}
$$

$$
R = W\left[0.04 + 0.96\left(0.5Q^3 + 0.5\max(V,U_{\mathrm{active}})\right)\right]
$$

The weights are hypotheses. A loss gets zero and a victory receives between 0.04 and 1. No reward depends on player HP, card names, community frequencies, skipping or deck size. The win-only control uses $W$ with identical training records and optimization. Changing the cycle measure **and** its weight together tests the combined intervention. It cannot identify the separate effects of these changes.

### Which damage qualifies?

1. Recover [same-turn resource transfers](v9_score.py) from draws, automatic plays following discards and attributed energy use. Each edge must connect two distinct physical instances with no creation record in the fight. A generated downstream card may still deal the damage.
2. Start from effective hits attributed to a play before the first enemy action. Trace same-turn edges upstream. Unobserved influence cannot earn credit.
3. Also consider an unowned hit after the turn's last play. First require a unique match between raw damage and an observed status amount of at least two. The same target and status instance must match on different turns at different amounts. The status must have a verified gain during a play. [Event matching](relay_trace.py) is observational.
4. Only the latest verified, unnested same-turn application before the tail settlement is considered. A positive effect receipt must equal the observed net increase. Limit all matching hits for that application to this increase and each hit to its actual life loss. Older accumulated amounts cannot simply be credited again. A fresh increase helps only through a recorded transfer. Partial observations can miss valid effects. Compatible timing and amounts alone cannot prove causation.
5. Credit an eligible impact once when at least one supplier or recipient on the path held the same role on a productive path on another turn in this fight. A multi-hit play alone cannot establish cross-turn reuse. End-of-run scoring can recognize the first half of a repeated interaction retrospectively. It never feeds back into earlier actions during that run.

### Checks kept out of the return

- **Exact pair** requires the same two physical instances in the same direction on two different turns. We count wins with such a pair, including verified fresh settlements. This stricter measure still overlaps the training objective.
- **Opportunity check** restricts to direct hits. Keep the physical cards actually played before enemy action and the graph in each turn. Uniformly permute eligible played identities independently inside each turn. If turns have $p,q$ distinct eligible cards, $k$ in common and $m,n$ distinct productive directed edges, the expected number of shared edges is $k(k-1)mn/[p(p-1)q(q-1)]$ when $k\ge2$, otherwise zero. Sum across unordered turn pairs. A pair present on three turns counts three times. [This expectation](weave_repeat.py) controls for opportunities to repeat. The null ignores differences in what the cards can actually do. It gives neither a p-value nor evidence of deliberate planning.
- **Stop drafting** uses the first optional, card-only Act III reward with exactly one skip on each of the first 16 development openings per hero and policy. Replay each legal action once from a cloned simulator state. Continue greedily with that policy. The natural action must reproduce all subsequent menus, choices, fight traces, bosses, deck, floor and result after rebasing the action counter. Compare skip against the actual choice only when the policy picked a card. The panels can diverge between policies. Never choose the best branch during inference. A winning skip does not prove the omitted card was useless under other futures.
- **Can the policy recognize a better win?** Within those forks, select menus where every choice won and at least one win scored high and another did not. Count high outcomes under the actual choice and under skip. The uniform reference sums the fraction of high choices over these menus. This retrospective subset cannot be recognized for certain at play time. An option winning once provides no safety guarantee.
- **Inventory sensitivity** compares the same menu in real inventories [matched on act and approximate size](RELAY_CONTEXT.md). The named lists are diagnostic only. No gradient depends on them.
- **Gradient stability** uses the 256-dimensional shared draft readout at initialization. For option features $h_i$, action $a$, training temperature $T$ and probabilities $p_i$, the first policy score derivative is $(h_a-\sum_i p_i h_i)/T$. Average it weighted by the corresponding cross-fitted advantages, with equal weight per character. At the initial policy the PPO clipping is inactive and the KL derivative is zero up to reconstruction error. The common route mass does not change a cosine. This calculation concerns the raw policy gradient before Adam, exclusively for this readout.
- **Residual direction** subtracts the projection of the rule gradient onto the win gradient, within each split and group. Refit the baseline separately on both halves of each of 64 balanced splits by opening, keeping the two heroes together. These are overlapping splits of the same data. The independent batch uses another 128 openings per hero, the same parent, and the same sampling and decision-level checks. It contributes no optimization step. Orthogonality alone does not identify human taste.

## Local use

Start with the [local setup](README.md#local-setup) and the simulator and weights matching [the parent run](RELAY_REPRO.md). Run the following inside `spirejoy`. Use the three actor files in the extracted bundle. The full game log uses the normal simulator. A compact score can require an additional replay with the snapshot observer.

```sh
uv run --locked python weave_views.py play Silent 97070000 --folder runs/weave/unpacked/weave --full
uv run --locked python weave_views.py play Ironclad 97070000 --folder runs/weave/unpacked/weave --full
```

## Reproduction

A clean clone lacks the parent checkpoints, generated Rust examples, calibration and behavior caches. Follow the [local prerequisites](RELAY_REPRO.md) first. The natural win-only sample, comparator manifests and fixed menu panel must be available. These commands use the pinned v0.111.0 simulator under `runs`.

```sh
uv run --locked python weave_capture.py
uv run --locked --with torch python weave_fit.py
uv run --locked python weave_trial.py --jobs 4
uv run --locked --with torch python weave_direction.py
uv run --locked python weave_extend.py --jobs 2
uv run --locked --with torch python weave_generalize.py
uv run --locked python weave_forks.py binary --build
uv run --locked python weave_forks.py weave
uv run --locked --with torch python weave_checks.py context binary
uv run --locked --with torch python weave_checks.py context weave
uv run --locked --with torch python weave_views.py choices
uv run --locked python weave_eval.py binary relay flux weave --jobs 3
uv run --locked python weave_views.py report
uv run --locked python weave_views.py review
uv run --locked python weave_review.py record
uv run --locked --with torch python weave_review.py render
uv run --locked python weave_views.py aggregate
cmp runs/weave/public.json results/weave.json
uv run --locked python weave_views.py package
```

All media, extracted traces, individual decisions, expanded diagnostics, model weights and offline review pages stay local. The repository contains code, documentation and aggregate results.
