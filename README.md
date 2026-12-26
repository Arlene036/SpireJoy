# SpireJoy · Scratch 44

SpireJoy learns A10 deck construction and combat for Ironclad and Silent from simulator self-play. The policy starts from random weights. A separate rule model scores observable combat outcomes. A directed knowledge graph contributes an optional bias at draft time. The offline research kit defaults to `joint44`. It leaves the live advisor unchanged.

**Status** — No full wins in 1,000 held-out starts per hero per arm. The combined update increases mean floor and the combat proxy. On 139 identical mixed discard menus, mean probability on a Sly option rises from 50.3% to 68.0%. None of the 1,000 Silent runs with the combined update demonstrates discard-funded draw followed by a credited outcome. Winning-run enjoyment remains unmeasurable.

[Full results and community pick rates](spirejoy/GRAPH44.md) · [Training protocol](spirejoy/GRAPH44_PLAN.md) · [Paired results](spirejoy/results/graph44.json) · [Fixed-state tests](spirejoy/results/graph44-fixed.json) · [Discard test](spirejoy/results/graph44-discard.json) · [Skip and graph checks](spirejoy/results/graph44-draft.json)

## Model

~~~text
PUBLIC INPUTS      Each bracket is one token or one instance of a token type
 Build  [run + hero] [boss] [map] [deck A ×2] [deck B+] [relic] [potion] ...
        [take C+] [take D] [take E] [skip]
 Fight  [run + hero] [enemy] [power] [hand A] [pile] [play B] [end turn] ...
 Choice [combat state ...] [discard A] [discard B+] [discard C] ...

     Per token   categorical IDs (32 fields) + public numeric fields (210)
                 section + type + pools + static content (48 fields)
                           [x0] [x1] [x2] ... [xn]
                                      |
             Shared embedding + Transformer block 1    width 32
                   U = RMSNorm(X)    2 heads × 16
                   Q = U Wq    K = U Wk    V = U Wv
                   Y = X + SelfAttention(Q,K,V)
                   H = Y + SwiGLU(RMSNorm(Y))   32 → 80 → 32
                                      |
                Build tower           |           Combat tower
         +---------------+------------+------------+---------------+
         |               |                         |               |
    Other build        Draft                  Turn action     In-fight choice
    Block 2B           Block 2D               Block 2T        Block 2C
    Frozen             Trained                Trained         Trained
         |               |                         |               |
   Each route uses its own RMSNorm and action head on [option, state, kind]
         |               |                         |               |
       logits        logits + g                  logits        logits + w·v
         |               |                         |               |
              Masked softmax over the current legal actions, T = 1

 g = directed graph bias for draft options only
 v = public numeric fields of one option / max(1, L2 norm)
 w = 210 learned coefficients, initialized at zero

 TRAINING ONLY      Independent rule model → encounter J or mean run J
                    Repeated simulated outcomes → relative logit loss
~~~

Each decision uses one shared block followed by exactly one private block. There is no textual prompt, learned query sequence or cross-attention. Both heroes use the same weights. The [graph](spirejoy/knowledge/README.md) adds 1.2 times the forward feature and 0.8 times the reverse feature to reward-card logits. Missing relations contribute zero. Graph data target 0.115.0 and the simulator targets 0.111.0.

## Training

The strict reference `strict44` uses PPO with half the run score in pretraining, followed by half the sum of full victory and run score. No full victories occurred in this training sample. The separate assisted starting point `parent44` includes progress and combat practice. Neither uses external policy weights or human decisions. There is no reward for particular cards, following the graph, skipping, deck size or remaining HP.

The [rule model](spirejoy/joyrm/settled30.py) averages encounter scores across all fights, including defeats. It weights effective burst at 35%, productive resource links at 30%, converted draw at 20% and productive reuse at 15%. This proxy has no human calibration.

[Offline updates](spirejoy/g44_train.py) use 18,315 complete menus from 3,072 self-play openings. The draft target includes assisted run return. Combat targets combine 60% encounter victory and 40% encounter score. Only pairs with the same strict ordering on all new continuations contribute to ranking. Training penalizes centered score shifts from the parent. It keeps the embedding, shared block, other build decisions and graph coefficients fixed. Evaluation uses no search.

## A10 results

Each column uses the same 1,000 independent test openings per hero. Each cell gives Act I clears, mean floor and mean rule score. No arm cleared Act II.

| Policy | Ironclad | Silent |
| --- | --- | --- |
| Win only from scratch | 0 · 1.949 · 0.0847 | 0 · 1.624 · 0.0834 |
| Joy pretraining | 0 · 6.038 · 0.1286 | 0 · 5.813 · 0.1517 |
| Strict two-stage | 2 · 7.226 · 0.1514 | 0 · 6.490 · 0.1867 |
| Assisted parent | 55 · 10.939 · 0.1871 | 15 · 9.628 · 0.2150 |
| Combined update | 61 · 11.419 · 0.1940 | 19 · 9.841 · 0.2237 |
| Combined, local win only | 57 · 11.430 · 0.1931 | 15 · 9.926 · 0.2209 |
| Combined, graph off | 59 · 11.436 · 0.1934 | 21 · 9.864 · 0.2236 |
| Combined, graph ×4 | 62 · 11.383 · 0.1950 | 22 · 9.814 · 0.2241 |

The graph ablations change inference only. Quadrupling its weight changes a draft in 595 of 2,000 runs. The paired intervals for mean floor and proxy changes include zero for both heroes. All intervals measure variability over openings at fixed trained weights.

## Reproduction

Run inside `spirejoy/` with the matching local game data and simulator build trees. Generated engine builds, weight files and raw episodes remain local. To regenerate the self-play inputs in a prepared workspace with empty run outputs, run the following commands first.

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
uv run --locked python g43_build.py
for arm in strict rank practice combine victory; do
  uv run --locked --with torch python g43_train.py "$arm" 4
done
uv run --locked python g43_eval.py 5 random43 joy43 parent43 strict43 rank43 practice43 combine43 victory43
uv run --locked --with torch python g43_report.py
~~~

Use the following commands for the current training, evaluation and offline package.

~~~sh
uv run --locked python g44_build.py
uv run --locked python g44_runner.py
uv run --locked python g44_probe.py
for split in pilot train panel; do
  uv run --locked python g44_data.py "$split" 9
done
uv run --locked --with torch python g44_train.py train
uv run --locked python g44_eval.py 6 random44 parent44 shared44 draft44 choice44 turn44 combat44 joint44 clear44
uv run --locked python g44_controls.py 6
uv run --locked python g44_scale.py 6
uv run --locked --with torch python g44_fixed.py
uv run --locked --with torch python g44_discard.py
uv run --locked --with torch python g44_draft_audit.py
uv run --locked python g44_report.py
uv run --locked python g44_release.py
~~~

The Apple Silicon package in `spirejoy/runs/g44/Scratch44.zip` includes a CPU runner, local weights, a separate scorer and a guide. After extraction, follow `START.md`. The 13 configurations include frozen references and inference-only controls.
