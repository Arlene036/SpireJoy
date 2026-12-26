# SpireJoy · Scratch 33

A shared Transformer with separate build and combat towers learns from self-play as Ironclad and Silent. An independent rule model scores observed combat outcomes. A directed graph adjusts draft logits. Training uses no author-trained weights, human decisions or preference labels.

**Research checkpoint.** No actor cleared A10. The retained policy passed Act 1 on 77/1,000 Ironclad starts and 10/1,000 Silent starts. It passed Act 2 once per hero. The fraction of enjoyable wins among wins remains undefined. Rule scores have no human calibration. The live game advisor is unchanged.

[Report and card distributions](spirejoy/GRAPH33.md) · [Protocol](spirejoy/GRAPH33_PLAN.md) · [Results](spirejoy/results/graph33.json) · [Initialization](spirejoy/results/graph32-origin.json) · [Fixed menus](spirejoy/results/graph33-fixed.json) · [Replication](spirejoy/results/graph33-confirm.json)

## Architecture

~~~text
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
             softmax over legal actions in the active tower

    Independent rule model → J from observed combat consequences
    Run outcomes → W, elite clear, Act 1 clear
    Paired run PPO + local battle PPO + hard-fight replay PPO
    Optional pairwise loss on draft and combat logits
                 gradients → both towers and shared block
~~~

The [policy](spirejoy/g26_model.py) embeds public state and legal action tokens. The build and combat towers have distinct second Transformer blocks and action heads. Each decision uses the shared block and one tower. Of 209,820 parameters, 209,810 are trainable. The [graph](spirejoy/knowledge/README.md) has ten fixed coefficients. The default adds 1.2 times the strongest missing support signal and 0.8 times the reverse supply signal to each draft logit. PPO recomputes the same adjustment. Unmapped cards get zero adjustment. The graph targets 0.115.0 and the simulator uses 0.111.0.

## Independent rule model

The [scorer](spirejoy/joyrm/settled30.py) averages over all recorded battles, including losses. It counts only the first eight turns, caps each component at one and requires attributed positive damage. It tracks delayed damage at settlement and verifies links from generated or newly marked instances to realized outcomes. Missing evidence can hide real effects.

~~~text
B = peak attributed damage in one turn / 60
C = peak productive resource transfers across adjacent turns / 3
F = productive extra draws, deduplicated by instance per turn / 4
E = productive instances reused with an incoming resource link / 4
J_b = .35 B + .30 C + .20 F + .15 E
J   = mean(J_b)
~~~

There is no reward for a particular name, agreement with the graph, skipping, deck size or remaining HP. J has no human calibration. It does not directly score build completeness.

## Training

The model descends from a random initialization with seed 261206. The common parent has 12,800 self-play runs, including joy-only pretraining and combat practice. Each arm starts a new Adam optimizer at 0.00065. All arms use 48 batches of eight openings per hero with two policy draws each, temperature 1, PPO ratio clipping to [0.8, 1.2] and up to two epochs. Each arm adds 1,536 natural runs. Branch simulation cost varies.

The [trainer](spirejoy/g33_train.py) compares two returns on the same opening. At selected draft menus it tries every legal action and centers the results under the sampling policy. The same graph coefficients enter sampling and PPO. Local battle panels score legal moves by 0.45 times the battle clear indicator plus 0.20 times battle J. Full-fight training uses four attempts from the same first decision in each elite and boss battle. It verifies the original replay, then gives each attempt its clear indicator minus the other three attempts' mean. This term has weight 0.12. Only natural paths advance the run.

| Actor | Terminal reward | Auxiliary training |
| --- | --- | --- |
| win | W | None |
| ppo | (W + J) / 2 + M | Local combat and full-fight replay |
| smooth | Same as ppo | As ppo plus symmetric draft comparisons |
| rank | Same as ppo | As ppo plus directional draft comparisons |
| dual | Same as ppo | As rank plus directional combat comparisons |

W records a complete A10 victory. M awards 0.15 once for clearing an elite and 0.35 once for clearing Act 1. Neither changes J. The [pair loss](spirejoy/g33_ranking.py) multiplies the logistic loss for the higher-return action by the absolute return gap, then averages over all unordered legal pairs per menu and over menus. Ties carry zero weight. The symmetric control gives both orders equal weight. Draft comparisons have coefficient 0.20 and combat comparisons 0.05.

## Evaluation

Each row covers the same two blocks of 500 unseen starts per hero, sampled without search. Linked-clears averages the within-run share of fights with both a productive transfer in the first three turns and a battle win. The victory-only arm made zero updates. Its exports match the parent. Selection prioritized A10 wins, then Act 2 and Act 1 clears. Results after selection are descriptive.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only | 0/1000 | 77 | 1 | 11.791 | 0.2444 | 24.2% | 0.0% (1/6250) |
| Ironclad | PPO | 0/1000 | 77 | 1 | 11.640 | 0.2375 | 22.8% | 0.0% (1/6121) |
| Ironclad | Symmetric | 0/1000 | 31 | 0 | 10.277 | 0.1934 | 14.0% | 18.4% (968/5270) |
| Ironclad | Draft ranking | 0/1000 | 30 | 0 | 10.056 | 0.1915 | 13.7% | 22.0% (1137/5179) |
| Ironclad | Dual ranking | 0/1000 | 17 | 0 | 10.028 | 0.1900 | 13.1% | 12.4% (646/5226) |
| Silent | Victory only | 0/1000 | 10 | 1 | 9.752 | 0.2940 | 45.9% | 0.0% (1/5152) |
| Silent | PPO | 0/1000 | 11 | 0 | 9.769 | 0.2975 | 46.1% | 0.0% (0/5137) |
| Silent | Symmetric | 0/1000 | 8 | 0 | 8.918 | 0.2170 | 28.6% | 21.7% (996/4580) |
| Silent | Draft ranking | 0/1000 | 8 | 0 | 8.653 | 0.2113 | 27.2% | 24.0% (1072/4463) |
| Silent | Dual ranking | 0/1000 | 5 | 0 | 8.539 | 0.2156 | 29.6% | 14.3% (645/4502) |

Draft ranking increased skipping and reduced productive combat. It reduced the Ironclad Act 1 clear rate by 4.7 percentage points relative to PPO, with a paired 95% interval of −6.6 to −2.9 points. The symmetric control lost 4.6 points. Swapping in the ranking build tower while keeping PPO combat fixed reduced J by 0.037 and 0.085 respectively on 192 starts per hero. A build export includes its own copy of the shared trunk. These comparisons cover a single training initialization.

On 128 fixed menus per hero, turning off graph logits changed the retained policy's top choice on 3 Ironclad and 2 Silent menus. For the rank actor, it changed 48 and 22. Estimated one-action return gains with the graph were only 0.00074 and 0.00007 for rank. Each action used four additional continuations under the same parent.

An [independent check](spirejoy/GRAPH33_CONFIRM.md) tested 192 further menus per hero. A candidate below 1% parent probability had to finish uniquely first on all three discovery streams. Against the parent's top choice on two reserved streams, 15/20 Ironclad and 12/12 Silent candidates had higher mean returns. The stricter filter changes the population. These labels never entered training.

## Offline replay

The local Apple Silicon archive contains the CPU simulator, scorer, PyTorch checkpoints and policy exports for all five arms. The default win export retains the parent. The trace option creates a new file.

~~~sh
chmod +x scratch33
uv run --no-project python play.py Silent 123901231
uv run --no-project python play.py Ironclad 123901360 --model ppo --trace example.json
uv run --no-project python play.py Silent 123901231 --model rank --no-graph
~~~

## Reproduction

Run from spirejoy with fresh experiment directories. The local simulator source tree, content tables, encoder and graph mapping are required. The first commands reconstruct the parent. Training does not read evaluation starts, videos or community statistics.

~~~sh
uv run --locked python g26_build.py
uv run --locked python g27_build.py
uv run --locked python g28_build.py
uv run --locked python g30_build.py
uv run --locked --with torch python g26_train.py two --arm two
uv run --locked --with torch python g27_graph.py strong
uv run --locked --with torch python g28_train.py practice
uv run --locked --with torch python g29_train.py delayed
uv run --locked --with torch python g30_train.py settled
uv run --locked python g31_build.py
uv run --locked --with torch python g31_train.py joint 2
uv run --locked python g32_build.py
uv run --locked --with torch python g32_train.py bridge 2
uv run --locked python g32_counter.py build
uv run --locked python g33_probe.py build
uv run --locked python g33_casefork.py build
for arm in win ppo smooth rank dual; do
  uv run --locked --with torch python g33_train.py "$arm" 2
done
uv run --locked python g33_probe.py 2
uv run --locked python g33_confirm.py 3
uv run --locked --with torch python g33_noise.py
uv run --locked python g33_eval.py 4 pre win ppo rank smooth dual rank-ppo ppo-rank dual-rank rank-dual
uv run --locked --with torch python g33_fixed.py
uv run --locked --with torch python g33_report.py
uv run --locked python g33_cases.py 4
uv run --locked python g33_casefork.py
uv run --locked python g33_release.py
~~~
