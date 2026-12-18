# Chord · Training and evidence

[中文报告](CHORD.md) · [Architecture](../README.md#architecture) · [Optimization](chord_fit.py) · [Loss](chord_loss.py) · [Results](results/chord.json)

## What comes from players

I inspected two new excerpts of human Ironclad play from 李日月轩 at two frames per second, without audio. Video timestamps below are approximate. This evidence motivates a measurement. We cannot infer a population preference, card mechanics or a causal chain from the frames.

- In [克隆杂耍 at 18:02](https://www.bilibili.com/video/BV1mS3d6iEet/?t=1082) the third player turn starts at 281/535 enemy HP. Around [18:08](https://www.bilibili.com/video/BV1mS3d6iEet/?t=1088) the display shows 228/535 with several matching zero-cost cards visible. Three matching card faces appear together around 18:10. At about 18:12 the display shows 146/535. The frames establish a flurry of matching plays and a drop in HP. They do not establish the identities of the physical copies, their origin or the source of every point.
- In [疯狂打交战 around 16:39–16:51](https://www.bilibili.com/video/BV1N58z6wEhQ/?t=999) the rightmost opponent drops from 187/419 to 68/419 over a turn boundary. Matching zero-cost attacks appear in hand. In the description the author also mentions enjoying the audiovisual impact of an attack in the first game. That is a separate source of appeal that event-only simulation cannot measure.

The [parallel copies check](chord_echo.py) asks how often at least three **different** instances of the same card type each deal effective damage on a single turn before the first enemy action. It uses the innermost logged play, excludes overkill, counts a multi-hit play as only one instance and resets groups between bosses. It reports all groups, those containing a generated instance and those with at least three generated instances. The associated damage share uses all effective damage in both final encounters. Equality of type is the only use of card identity in this test. It is excluded from the return, gradient, sampler and model selection. Replay of a single instance is a separate phenomenon.

The terminal rule draws on [earlier evidence of sustained interactions](WEAVE_METHODS.md) and [human examples of repeated draws and delayed outcomes](HORIZON_VIDEO.md). The two excerpts above serve as a new coverage test. Player footage, actions, comments, ratings and community counts supply no training labels. This is reinforcement learning with a designed proxy for player experience. It does not fit a human preference model.

## Trial

We reuse one set of 128 complete simulated games per character from a common stochastic parent. The 195,395 multi-action decisions include 5,435 draft menus. [Reward reconstruction](weave_fit.py) verifies trajectory identity and tensor alignment. A [separate check](chord_coverage.py) counts how many multi-option reward menus contained each diagnostic card, how many times it was picked, and how many distinct menus gave it a branch. The list of cards comes from the published community table. The sampling code never consults it.

Each policy learns from a single terminal payment. Define $W$ as a binary victory indicator and use $R$ for the rule arm.

$$
R=W\left[0.04+0.96\left(0.50 Q^3+0.50\max(V,U_{\rm active})\right)\right].
$$

$Q$ summarizes calibrated burst, cycle, conversion, linked resources and repeat damage. $V$ measures productive replay after an extra draw. $U_{\rm active}$ requires repeat supply or receipt between retained instances across turns. See the [definitions](../README.md#terminal-score) and [delayed accounting](WEAVE_METHODS.md#which-damage-qualifies). Enemy HP loss is capped at actual damage. No term rewards player HP, taking risks, deck length, skipping, picking a named card or matching human picks. Losing pays zero. A win pays from 0.04 to 1. Both training arms share the same sampling budget, data, initialization and optimizer.

### Who gets extra simulations

The original [ordinal schedule](junction_collect.py) takes 12 training states per character and act. The current sample contains 72 menus with four legal options each. Three stochastic continuations per option enter training and one remains separate. Outcomes of forced choices supply within-state comparisons only. Each branch resumes the parent policy for the entire rest of the game, including draft, removal and combat. Paired streams use common initial random numbers. Different paths can consume them differently.

For each menu, [compute the mean variance](chord_extend.py) across the three training streams of the difference between the two win indicators of each unordered pair. Within each character and act, take the three menus with largest variance, breaking ties by stable key. Advance the policy stream generator beyond all four previous streams. For each of those 18 menus try **every** legal action on six further streams, with four for training and two for checking. All menus keep equal weight in the loss. Repetition changes precision and cannot add a previously absent menu.

| Partition | Initial | Additional | Total |
| --- | ---: | ---: | ---: |
| Training continuations | 864 | 288 | 1,152 |
| Reserved continuations | 288 | 144 | 432 |

The observer checks full natural prefixes, hidden and input bytes, action draws, fork indices and contiguous offsets. [Training](chord_fit.py) reads only the training files. The held streams retain the same openings and environment seeds. The comparison of three versus seven samples uses only the two new reserved streams and only the expanded menus.

### Joint PPO

The first three Transformer blocks stay frozen. Both fourth blocks, final norms, fusion layers and output weights train for three full-batch Adam steps. For each route use a four-fold ridge prediction on other openings within the same character. Normalize residuals by the root mean square for that character and route. Both characters have equal mass per route. Drawn actions use temperature 2.5 on draft menus, usually 1 elsewhere and occasionally 5 in combat. Use the same sampling temperature for the old and current policy at a recorded decision.

$$
G=\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A), \qquad
\rho = \pi_\theta(a\mid x)/\pi_0(a\mid x).
$$

$$
L=\sum_{k}m_k\,\mathbb E_k\!\left[-G+b_kD_{\rm KL}(\pi_0\Vert\pi_\theta)\right]+0.20 L_{\rm menu}.
$$

| Route | Mass $m_k$ | KL coefficient $b_k$ | Mean KL limit | Learning rate |
| --- | ---: | ---: | ---: | ---: |
| Draft | 0.55 | 0.025 | 0.045 | 0.003 for the readout |
| Other build | 0.20 | 0.10 | 0.005 | 0.00016 including the shared build block |
| Combat | 0.25 | 0.20 | 0.0015 | 0.00005 |

A proposal over any route limit is interpolated halfway back toward the preceding accepted weights and checked again. Repeated failure aborts the run. The menu gradient reaches the build tower. Both towers receive PPO gradients from the same end-of-run return.

### Comparing options

For returns $r_{it}$ and $r_{jt}$ in continuation $t$, define $d_t=r_{it}-r_{jt}$. Assign zero to the ratio when both lose. Let $T$ be the number of training streams at this state.

$$
p_{ij}=\frac12+\frac{1}{2T}\sum_{t=1}^T
\frac{d_t}{|d_t|+0.25(r_{it}+r_{jt})}.
$$

Center logits within legal actions at each menu after dividing by 2.5. Flatten the 72 menus to vectors $x$ for the parent and $y$ for the current policy. Remove the single direction in which every margin is multiplied by the same factor. That change alone cannot alter any top choice.

$$
u=y-x\frac{x^\top y}{x^\top x},\qquad
L_{\rm menu}=\mathbb E_s\,\mathbb E_{i<j\mid s}\left[\operatorname{BCE}\big(\sigma(u_i-u_j),p_{ij}\big)\right].
$$

The projection is differentiable. Every menu receives equal weight. Within each menu each unordered pair receives equal weight. A comparison tie asks for no relative movement in the projected space.

### Final constrained fit

After the last joint step, keep all weights except the existing 256-component draft readout fixed. For each option use the post-SiLU feature divided by temperature. Let $F$ contain centered features at the natural menus and $z$ the corresponding centered parent logits. Weight both by the square root of the natural menu weight divided by the legal option count. $A$ contains within-menu feature differences on the 72 fork menus. Their targets $b$ are the original logit differences plus $2\operatorname{logit}(p_{ij})$ in sampling units. Weight $A,b$ by the square root of the pair's equal-menu mass. $w_P$ denotes the post-PPO draft vector.

$$
\min_w\ \|Aw-b\|_2^2+0.5\|Fw-z\|_2^2+0.001\|w-w_P\|_2^2
\quad\text{subject to}\quad z^\top Fw=z^\top z .
$$

The first term fits relative evidence, the next controls displacement on all training menus, and the last stabilizes poorly supported directions. The equality fixes one pooled slope. Individual decisions can still become sharper or flatter. Solve in float64, then take the largest interpolation fraction toward this solution from a positively rescaled $w_P$ satisfying the same constraint, subject to mean draft KL at most 0.04275. Store float32 and recheck. The target scale, anchor, ridge and safety margin are design choices. This stage adds no inference module. The trial changes sampling, projection and readout fitting together. Separate attribution to any one requires ablations.

## Checks and limits

- [Export audit](chord_audit.py) compares the actual inference scores with training outputs. For any head-to-head pair where a challenger beats the parent's favorite on the training target, it counts whether the margin moved toward that challenger. A positive change need not flip rank. The separate check on 1,343 earlier development screens estimates a fresh unweighted slope over legal entries.
- For jointly winning pairs, compare the sign of the sum of rule differences on training joint wins to the sign on each reserved joint win. Exclude ties. The denominator varies with coverage. A [matched recheck](chord_repeat.py) separately counts gains and regressions on the intersection of comparable pairs. Pairs from the same state are dependent. A separate test selects one action per menu, resumes the parent and averages all reserved outcomes within that menu before averaging menus.
- Two fixed executors supply earlier development menus at the first eligible Act III reward for each of 16 starts per character. We score one choice at each screen and compare the saved continuations. These screens, the 2,054 fixed-menu probes and the inventory substitutions are diagnostics. The substitutions do not establish winning strategies.
- The five autonomous policies use the same fresh 64 greedy openings per character, disjoint from the training sample and earlier development panel. Paired intervals resample whole openings with both characters together 5,000 times. They omit training variance. The threshold was frozen before this trial at the 75th percentile of calibration wins. Its underlying score overlaps the rule. Passing this proxy alone would not establish human enjoyment. The final 1,000 per character remain separate.

### How much more could the menus cover?

The [schedule comparison](chord_breadth.py) is prospective. It uses all four-option reward menus in the 256 training trajectories. Starting with an empty set, cycle through acts 1, 2 and 3. At each step select an unused opening and menu that contribute the most previously unseen opaque action keys. The tie break is by opening key and decision index. An arbitrary bijection on action keys cannot change the plan. The report counts distinct card offers afterward and repeats the calculation starting with the actual 36 menus per character. These are potential coverage counts with no forced simulations or policy impact. In particular, seeing a component once does not show how to respond to different surrounding inventories.

## Run locally

Use the [local setup](README.md#local-setup) and the [parent and observer prerequisites](JUNCTION_METHODS.md#run-locally) with matching simulator builds, local logs and reference checkpoints. Run from `spirejoy`. Files with raw games, video or weights are excluded from Git.

```sh
uv run --locked python chord_extend.py collect --jobs 4
uv run --locked python chord_extend.py audit
uv run --locked --with torch python chord_fit.py
for arm in instinct victory junction binary chord
do
    uv run --locked python chord_trial.py "$arm" --jobs 5
done
uv run --locked --with torch python chord_audit.py
uv run --locked --with torch python chord_views.py choices
uv run --locked --with torch python chord_views.py contexts
uv run --locked python chord_views.py report
cp runs/chord/report.json results/chord.json
uv run --locked python chord_views.py package
```

Extract `SpireJoy-Chord.zip` into `runs/chord/unpacked`. Use `chord` for the rule model and `binary` for the matched win-only model. The full output requires the corresponding local simulator. Compact scores also require the passive observer when an episode qualifies for delayed evidence.

```sh
uv run --locked python chord_views.py play Silent 97090000 --folder runs/chord/unpacked/chord --full
uv run --locked python chord_views.py play Ironclad 97090000 --folder runs/chord/unpacked/binary
```

`review.html` compares exact inventories and trajectories. `choices.html` compares common menus. `forks.html` shows all endings on fixed Act III screens. None of these pages feeds player choices to the model.
