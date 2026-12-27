# SpireJoy · Scratch 66

A shared Transformer learns to build decks and play battles for Ironclad and Silent at A10. Every trainable parameter starts from random initialization. The simulator, public observation schema, static content features, directed graph and one-turn search are available from the start. No champion parameters, human actions, card preferences, remaining HP, deck length or skip bonuses enter training.

The primary actor cleared the first boss in 133 of 1,000 Ironclad runs and 56 of 1,000 Silent runs. It finished neither set with a win. The fraction of wins with rule highlights is undefined. The policy skipped 13 of 13,359 draft menus. This research checkpoint is unsuitable for live advice.

The matched timing experiment found no clear first-boss advantage from postponing the win reward. Timing minus joint was −0.3 percentage points for Ironclad (95% paired interval −1.3 to +0.7) and +0.2 for Silent (−0.7 to +1.1). In the graph assignment test, higher-scored candidates gained probability, but the measured return differences versus shuffled bonuses include zero for both heroes. These estimates come from one training seed.

[Detailed results in Chinese](spirejoy/GRAPH66.md) · [Policy training](spirejoy/g66_train.py) · [Rule model](spirejoy/joyrm/settled30.py) · [Evaluation](spirejoy/results/graph66.json) · [Reward timing](spirejoy/results/graph66-timing.json) · [Graph assignment test](spirejoy/results/graph66-graph.json)

## Architecture

~~~text
POLICY     One bracket per input token. Counts depend on the visible state.

 Build   [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
         [take C+] [take D] [take E] [skip]
 Combat  [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice  [combat state ...] [discard Y] [discard Z]

      Per token   ID / kind / section / pooled IDs + numeric MLP
                  32 categorical slots + 210 numeric + 48 static
                  symlog → Linear(48) → SiLU → Linear(32)
                     [x0] [x1] [x2] … [xn]   width 32
                                  |
                       Shared Transformer block 1
                  /                                  \
        Build block 2B                       Combat block 2C
             RMSNorm                              RMSNorm
      option_i, global, kind_i             option_i, global, kind_i
        Build MLP → z_i                      Combat MLP → z_i
                 |                                    |
      + 1.2 gap_i + 0.8 supply_i         + clip((Q_i − max Q)/12, −9, 0)
         directed graph                     public combat search
                 |                                    |
          temperature 1                     temperature 1
       legal action softmax                   legal action softmax

 Each head    z_i = wᵀ SiLU(Wo option_i + Wg global + Wk kind_i + b) + c
 Each block   U = RMSNorm(X)                     2 heads × 16
              Q = U Wq, K = U Wk, V = U Wv
              Y = X + SelfAttention(Q, K, V)
              H = Y + SwiGLU(RMSNorm(Y))          32 → 80 → 32

TRAINING     Same neural initialization for both heroes and all arms

 Random weights → 64 batches of J / 2 → 96 batches of (J + W) / 2
                                          8 new pairs + 8 restart pairs
 Control        → 64 batches of W     → 96 batches of W

 Combat events → separate rule model → J      Victory → W
                                      |
             Sample 10 draft and 6 combat fork sites per batch
                       Try each available action
               /                                    \
   Draft PPO on swept menus only       Other build + combat PPO
   (other draft rows withheld)         paired returns except at forks
                    \                            /
                     + 0.25 × combat menu loss
                                  |
                    Shared + Build + Combat update

 TEST        New floor-one starts. Frozen Pulse scores final boss fights on wins.
~~~

Each bracket represents one state or action token. Slot widths refer to fields within each token. The policy reads public numeric features and static rules. The graph contributes a fixed score on draft menus after the neural head. It measures gaps relative to existing components and the supply of complementary components. It does not directly supervise the policy. Combat search tests each legal action in three resampled worlds with four continuations per world. The rollout bonus is part of both action sampling and PPO probability reconstruction.

## Objective

The independent rule model averages four clipped measures across all recorded fights, including losses. B measures peak effective output in a turn, C tracks productive links over adjacent turns, F measures effective extra draws and E counts distinct instances used productively again after receiving support. J is a proxy. A separate frozen Pulse rule reviews the final two boss fights on wins. Neither measures a human rating.

$$
J=\operatorname{mean}_{b}(0.35B_b+0.30C_b+0.20F_b+0.15E_b)
$$

$$
R_{1:64}=J/2,\qquad R_{65:160}=(J+W)/2,\qquad W=\mathbb{1}[\text{run won}]
$$

A batch pairs two stochastic trajectories from each of 16 starts. The first stage uses floor-one starts. Stage two uses eight new pairs and eight self-play restarts. Only actions after a restart are trainable. Training draws ten draft and six combat menus per batch for all-legal sweeps. On swept decisions, PPO integrates over old action probabilities, centering each action return on the old expected return. Other build and combat decisions use paired return differences. Unswept drafts are excluded.

$$
L=0.30L_{\rm draft}+0.15L_{\rm build}+0.55L_{\rm combat}
-\frac{0.25}{M}\sum_{s\in\text{combat sweeps}}\frac{1}{n_s}\sum_a(R_{sa}-\bar R_s)\operatorname{clip}(\log\rho_{sa},-0.2,0.2)
$$

Each policy loss is the negative clipped PPO objective with ratio bounds 0.8 and 1.2. The additional term uses the uniform mean return of the legal actions at that combat decision. M counts all swept menus. Adam uses a learning rate of 0.00065 with global gradient norm capped at 0.5. A batch allows up to two steps with a KL check at 0.012.

## Matched A10 results

All settings share 1,000 new floor-one starts per hero. The win control uses W alone. Base stops after the first stage. Bare disables the graph throughout training. Off, boost and deep freeze the full policy and respectively disable the graph, scale it by four or use two-turn search. Empty denominators are shown as a dash.

| Hero | Model | Act1 | Act2 | Wins | Highlights/wins | Highlights/runs | J | Skips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 31 | 0 | 0 | — | 0.0% (0/1000) | 0.1712 | 20.7% (1154/5581) |
| Ironclad | base | 105 | 2 | 0 | — | 0.0% (0/1000) | 0.2143 | 0.5% (33/7005) |
| Ironclad | full | 133 | 1 | 0 | — | 0.0% (0/1000) | 0.2328 | 0.1% (4/7189) |
| Ironclad | bare | 122 | 2 | 0 | — | 0.0% (0/1000) | 0.2386 | 0.3% (25/7143) |
| Ironclad | off | 139 | 2 | 0 | — | 0.0% (0/1000) | 0.2287 | 0.1% (8/7276) |
| Ironclad | boost | 137 | 6 | 0 | — | 0.0% (0/1000) | 0.2332 | 0.1% (4/7217) |
| Ironclad | deep | 120 | 1 | 0 | — | 0.0% (0/1000) | 0.224 | 0.1% (4/6866) |
| Silent | win | 8 | 0 | 0 | — | 0.0% (0/1000) | 0.1967 | 21.8% (1095/5028) |
| Silent | base | 35 | 0 | 0 | — | 0.0% (0/1000) | 0.2508 | 0.4% (25/5582) |
| Silent | full | 56 | 1 | 0 | — | 0.0% (0/1000) | 0.294 | 0.1% (9/6170) |
| Silent | bare | 49 | 0 | 0 | — | 0.0% (0/1000) | 0.2954 | 0.2% (15/6113) |
| Silent | off | 57 | 0 | 0 | — | 0.0% (0/1000) | 0.2921 | 0.1% (8/6189) |
| Silent | boost | 57 | 0 | 0 | — | 0.0% (0/1000) | 0.291 | 0.1% (5/6106) |
| Silent | deep | 33 | 0 | 0 | — | 0.0% (0/1000) | 0.2712 | 0.1% (7/5701) |

## Timing control

No rollout won in the first 64 batches of the primary study. In those batches, adding a win reward would have left every return unchanged. To isolate reward timing, three new arms each run 32 batches with matched restarts beginning in batch one. Timing postpones the win term until batch 17. Joint includes it throughout. Binary trains on wins alone. Only compare timing with joint to estimate the effect of postponing the win term.

| Hero | Model | Act1 | Act2 | Wins | Highlights/wins | J | Skips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 31 | 0 | 0 | — | 0.1726 | 19.2% (1075/5585) |
| Ironclad | joint | 33 | 2 | 0 | — | 0.1794 | 10.0% (587/5895) |
| Ironclad | timing | 30 | 3 | 0 | — | 0.1798 | 10.0% (586/5877) |
| Silent | binary | 8 | 0 | 0 | — | 0.2035 | 19.8% (1010/5108) |
| Silent | joint | 19 | 0 | 0 | — | 0.2133 | 10.7% (566/5288) |
| Silent | timing | 21 | 0 | 0 | — | 0.2133 | 9.9% (521/5281) |

## Draft behavior

The [community data](spirejoy/results/graph15.json) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0. Counts are picks per offered menu. Cards shown twice in the same menu count once. Route and survival affect which offers appear. The graph targets v0.115.0 and mapping gaps are possible.

| Card | Community | Win | Full | Bare | Off | Boost |
| --- | --- | --- | --- | --- | --- | --- |
| Juggling | 11.1% (1571/14151) | 19.9% (34/171) | 2.6% (6/229) | 3.6% (7/195) | 2.2% (5/228) | 8.4% (19/227) |
| Thrash | 39.7% (2213/5572) | 17.6% (3/17) | 48.3% (14/29) | 73.3% (22/30) | 59.3% (16/27) | 25.9% (7/27) |
| Bloodletting | 57.3% (7557/13184) | 37.4% (61/163) | 55.9% (128/229) | 61.3% (136/222) | 46.3% (107/231) | 59.8% (131/219) |
| Stoke | 49.7% (2782/5602) | 34.8% (8/23) | 10.7% (3/28) | 46.9% (15/32) | 17.1% (6/35) | 29.4% (10/34) |
| Master Planner | 15.2% (736/4847) | 16.7% (3/18) | 3.8% (1/26) | 0.0% (0/14) | 0.0% (0/22) | 10.5% (2/19) |
| Corrosive Wave | 13.0% (617/4748) | 25.0% (4/16) | 22.7% (5/22) | 29.4% (5/17) | 20.8% (5/24) | 40.0% (10/25) |
| Grand Finale | 3.7% (183/4907) | 9.1% (1/11) | 66.7% (18/27) | 46.7% (7/15) | 72.7% (16/22) | 47.8% (11/23) |
| Prepared | 37.7% (12205/32390) | 31.5% (146/464) | 57.3% (315/550) | 80.2% (441/550) | 54.1% (302/558) | 61.7% (337/546) |
| Acrobatics | 45.0% (4977/11060) | 31.5% (51/162) | 11.5% (24/208) | 17.6% (34/193) | 12.1% (25/206) | 31.9% (66/207) |
| Adrenaline | 76.0% (3707/4877) | 17.6% (3/17) | 77.3% (17/22) | 92.9% (13/14) | 77.3% (17/22) | 54.2% (13/24) |
| Envenom | 28.1% (1372/4886) | 54.5% (6/11) | 0.0% (0/20) | 0.0% (0/19) | 0.0% (0/26) | 23.8% (5/21) |

## Reproduction

Run inside [spirejoy](spirejoy/) in the locked simulator environment on a fresh output tree. The [mechanics import guide](docs/bring-your-own-game.md) describes the optional game installation. The runner patches use the local research build at `runs/g39/fast/build`. No author policy weights are required. The first block prepares shared self-play states, held evaluation panels and the diagnostic replay. Reuse existing verified banks if available.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py wide 3
for arm in victory strict; do
  uv run --locked --with torch python g57_train.py "$arm" 3
done
for arm in victory strict; do
  uv run --locked --with torch python g59_train.py "$arm" 2
done
uv run --locked python g60_mix.py
uv run --locked --with torch python g60_train.py victory 2
uv run --locked --with torch python g61_train.py victory 2
uv run --locked --with torch python g61_strict.py 4
uv run --locked python g62_mix.py
uv run --locked python g62_bank.py 9
uv run --locked python g62_expand.py 8
uv run --locked python g62_front.py 8
uv run --locked python g62_widen.py 9
uv run --locked python g62_play.py
uv run --locked python g62_panel.py hold 3
uv run --locked python g63_mix.py
uv run --locked python g63_bank.py 8
uv run --locked python g63_front.py 8
uv run --locked --with torch python g63_train.py wide 3
uv run --locked python g64_mix.py
uv run --locked --with torch python g62_train.py full 2
uv run --locked python g62_run.py 4 full
~~~

Prepare the reference controls and graph rescaling once. The two reference policies use the same random initialization and schedule. No tensor from the reference actors initializes a training arm.

~~~sh
for arm in full mixed win; do
  uv run --locked --with torch python g65_train.py "$arm" 3
done
uv run --locked python g65_play.py
for arm in full bare win; do
  uv run --locked --with torch python g66_train.py "$arm" 3
done
for arm in timing joint binary; do
  uv run --locked --with torch python g66_timing.py "$arm" 2
done
uv run --locked python g66_short.py 2 timing joint binary
uv run --locked --with torch python g66_short.py report
uv run --locked python g66_bank.py 2
uv run --locked --with torch python g66_study.py
uv run --locked --with torch python g66_credit.py
uv run --locked python g66_run.py 3 full win bare base aux win65 off boost deep
uv run --locked python g66_panel.py 3
uv run --locked python g66_review.py 2 full win bare aux
uv run --locked python g66_review.py merge
for job in execution search followup wins picks; do
  uv run --locked python "g66_${job}.py"
done
for job in audit graph report; do
  uv run --locked --with torch python "g66_${job}.py"
done
uv run --locked python g66_release.py
~~~

The bank search found zero additional winning openings, so this reproduction omits the conditional curriculum arms. The local macOS Apple Silicon package `runs/g66/Scratch66.zip` includes a CPU runner and frozen weights. Packaging replays both heroes for every setting after extraction. GitHub contains the training and evaluation code and aggregate results. The game advisor is unchanged.
