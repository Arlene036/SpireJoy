# SpireJoy · Scratch 56

SpireJoy studies whether joint deck building and combat can learn from a terminal enjoyment score before the agent wins a run. Both characters start from the same randomly initialized policy. There are no champion weights, human action labels or card-specific incentives.

**Result.** On 1,000 held-out A10 starts per hero, two-stage PPO and two-turn search raised Act 1 clears from 35 to 159 for Ironclad and from 9 to 49 for Silent against the matched win-only control. No configuration won a run. The policy almost stopped skipping rewards. The win term supplied no gradient, so this experiment cannot establish the benefit of adding wins in stage two.

[Detailed results and community picks](spirejoy/GRAPH56.md) · [Protocol](spirejoy/GRAPH56_PLAN.md) · [Matched trials](spirejoy/results/graph56.json) · [Fixed menus](spirejoy/results/graph56-audit.json) · [Replay validation](spirejoy/results/graph56-validate.json) · [Usage](spirejoy/results/graph56-usage.json) · [Post-test replay](spirejoy/results/graph56-case.json)

## Policy

~~~text
PUBLIC TOKENS   One bracket = one token. Entity lists vary with the state.
 Build  [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
        [take C+] [take D] [take E] [skip]
 Combat [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice [combat entities ...] [discard Y] [discard Z]

      Per token  ID / kind / section / pooled IDs + numeric MLP
                 32 categorical fields, 210 numeric incl. 48 static
                       [x0] [x1] [x2] … [xn]   width 32
                                   |
                        Shared Transformer block 1
                    /                              \
           Build block 2B                    Combat block 2C
                RMSNorm                            RMSNorm
      [option_i, global, kind_i]         [option_i, global, kind_i]
           Build MLP → z_i                    Combat MLP → z_i
                    |                              |
         + 1.2 gap_i + 0.8 supply_i       + clip((Q_i − max Q)/12, −9, 0)
           draft offers only                  combat lookahead only
                    |                              |
        softmax over legal options       softmax over legal options
           including skip                     including end turn

 Per block   U = RMSNorm(X)                     2 heads × 16
             Q = U Wq, K = U Wk, V = U Wv
             Y = X + SelfAttention(Q, K, V)
             H = Y + SwiGLU(RMSNorm(Y))          32 → 80 → 32

 Training    Completed fight events → independent rule-based JoyRM → J
             Matched trajectories + all legal forks → PPO for both towers
~~~

[The shared backbone](spirejoy/g26_model.py) embeds public state and legal options. The two attention blocks on each path use width 32 and two heads. The first is shared, the second is specific to build or combat. The logits of all legal actions are normalized together. The same fixed offsets are applied at sampling time and when [recomputing PPO probabilities](spirejoy/g56_train.py).

**Draft.** A directed graph supplies a positive offset for candidates that fill a gap or already have support. Among ten available relation features only these two have nonzero coefficients. Acquisition order has no direct weight. The prior enters after the build readout and cannot send a relationship token through attention. Absent edges contribute zero. The graph targets v0.115.0 while the simulator targets v0.111.0.

**Combat.** For each legal action the planner resamples hidden information in three worlds. Each world uses the best of four one-turn trials or two two-turn trials. World scores are averaged. The second turn receives half weight. The short rollout score covers effective damage, blocked and cancelled threats, kills, potion use and combat outcomes. Only the first action is executed. The comparison fixes the maximum number of simulated turn slots per candidate. Actual compute varies with early termination, branching and episode length.

## Training

The independent [rule-based reward model](spirejoy/joyrm/settled30.py) scores every completed trajectory, including losses. It averages per-fight capped scores for burst damage, witnessed resource chains, productive draw and supported reuse. Graph agreement, card names, remaining HP, deck size and skips earn no reward. Public gameplay observations motivated the delayed payoff check. They supply no training decisions or human ratings.

$$
J=\operatorname{mean}_{b}\left(0.35B_b+0.30C_b+0.20F_b+0.15E_bight)
$$

$$
R_1=J/2,\qquad R_2=(J+W)/2,\qquad R_{\mathrm{control}}=W
$$

Each training arm uses 128 batches of 32 main trajectories. Stage one masks the full-run win bit on both primary and branched trajectories for 64 batches. Stage two restores it. Matched streams use return differences. A sampled set of menus receives complete legal-action coverage, including skip where available. At each such menu the probability-weighted centered returns replace the sampled advantage. The clipped PPO loss uses a ratio range of 0.8 to 1.2 and weights of 0.30 for draft, 0.15 for other build choices and 0.55 for combat. The two towers share gradients. Adam uses a learning rate of 0.00065 and at most two updates per batch.

## A10 results

The same 1,000 opening seeds are used in each row. J includes failed runs. Highlight wins per start were zero. Highlight wins per victory are undefined. No human assessment was performed.

| Hero | Training and inference | Act 1 clears | Act 2 clears | Wins | Skip rate | Mean J |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ironclad | Win only | 35 | 0 | 0 | 19.05% | 0.1750 |
| Ironclad | Joy pretraining | 38 | 0 | 0 | 1.40% | 0.1904 |
| Ironclad | Two stages, two turns | 159 | 6 | 0 | 0.22% | 0.2367 |
| Ironclad | Graph off at test | 140 | 2 | 0 | 0.34% | 0.2345 |
| Ironclad | Graph off throughout | 78 | 1 | 0 | 1.71% | 0.2152 |
| Ironclad | Two stages, one turn | 181 | 12 | 0 | 0.33% | 0.2534 |
| Ironclad | One-turn training, two-turn test | 176 | 6 | 0 | 0.32% | 0.2477 |
| Ironclad | Two stages, search off | 0 | 0 | 0 | 0.47% | 0.0911 |
| Silent | Win only | 9 | 0 | 0 | 21.40% | 0.1918 |
| Silent | Joy pretraining | 14 | 1 | 0 | 1.44% | 0.2161 |
| Silent | Two stages, two turns | 49 | 1 | 0 | 0.17% | 0.2903 |
| Silent | Graph off at test | 46 | 0 | 0 | 0.20% | 0.2882 |
| Silent | Graph off throughout | 33 | 1 | 0 | 1.24% | 0.2604 |
| Silent | Two stages, one turn | 72 | 1 | 0 | 0.42% | 0.3119 |
| Silent | One-turn training, two-turn test | 78 | 0 | 0 | 0.61% | 0.3004 |
| Silent | Two stages, search off | 0 | 0 | 0 | 0.00% | 0.0909 |

The matched win-only control received no updates. The scratch neural policy still depends heavily on search. Without search neither character cleared Act 1. Tests switch the graph off at inference and also retrain without the graph. A separate self-play control checks the search correction with a different training budget. The live advisor was not changed.

## Reproduction

Run inside `spirejoy/` with [the local simulator trees](spirejoy/GRAPH50_SETUP.md), the project environment and fresh output directories. These commands build the simulator variants and run the independently initialized policies. No external checkpoint is required for these arms.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py victory 3
uv run --locked --with torch python g56_train.py deep 3
uv run --locked --with torch python g56_train.py wide 3
uv run --locked --with torch python g56_graph.py 4
uv run --locked python g56_panel.py 2
uv run --locked --with torch python g56_audit.py
uv run --locked --with torch python g56_validate.py
uv run --locked python g56_eval.py 6 win pre full off raw cold wide toWide toDeep bareWide noCancel
uv run --locked python g56_cross.py 7
uv run --locked python g56_case.py
~~~

For the complete report, the development pilot and auxiliary controls require the project's self-play banks. Build them first when missing. The auxiliary models never initialize the scratch policies.

<details>
<summary>Self-play prerequisites</summary>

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
uv run --locked python g51_bank.py 8 train panel
uv run --locked python g52_infer.py
uv run --locked --with torch python g52_train.py
uv run --locked --with torch python g52_ppo.py 6
uv run --locked --with torch python g52_ablate.py
uv run --locked python g52_panel.py 4
uv run --locked python g53_runner.py
uv run --locked python g53_screen.py 7
uv run --locked python g53_data.py 9 train panel
uv run --locked --with torch python g53_nav.py
uv run --locked --with torch python g53_plain.py
uv run --locked --with torch python g53_ppo.py 5 edge plain
uv run --locked python g54_runner.py
uv run --locked python g55_bank.py 9 train panel
uv run --locked --with torch python g55_train.py
~~~

</details>

~~~sh
uv run --locked python g56_pilot.py 6
uv run --locked python g56_eval.py 6 base guard dual both
uv run --locked python g56_credit.py 3
uv run --locked python g56_review.py 4
uv run --locked python g56_report.py
uv run --locked python g56_release.py
~~~

The local Apple Silicon bundle is written to `spirejoy/runs/g56/Scratch56.zip`. Extract it and follow `START.md`. Packaging checks all 32 actor and hero combinations against the recorded first opening, including the draft sequence, floor, outcome and terminal J. Only the code and aggregate research results are committed. The simulator, weights and raw runs stay local.
