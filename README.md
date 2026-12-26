# SpireJoy · Scratch 45

An A10 research policy for Ironclad and Silent trained from random initialization in a local simulator. Two Transformers share an input block. A directed knowledge graph informs card selection. An independent rule model scores combat events. The offline kit defaults to `joint45` and leaves the live advisor unchanged.

**Result** — Across 16 configurations with 1,000 paired starts per hero, no policy won a full run. The combined policy cleared Act I on 78 Ironclad and 37 Silent starts. Tactical training accounts for most of the improvement over the frozen parent. The draft correction raises the proxy while reducing one measure of Ironclad exhaust and reuse. Human enjoyment and the share of enjoyable wins remain unmeasured.

[Full report and community pick rates](spirejoy/GRAPH45.md) · [Protocol](spirejoy/GRAPH45_PLAN.md) · [Paired results](spirejoy/results/graph45.json) · [Fixed states](spirejoy/results/graph45-fixed.json) · [Graph effects](spirejoy/results/graph45-graph.json) · [Finishing turns](spirejoy/results/graph45-finish.json) · [Skip check](spirejoy/results/graph45-confirm.json)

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
    Frozen             Frozen                 Frozen          Frozen
         |               |                         |               |
             Final RMSNorm + action head on [option, state, kind]
         |               |                         |               |
        z_B          z_D + g + d_D             z_T + d_T       z_C + w·v
         |               |                         |               |
                 Softmax over legal options, temperature = 1

 TRAINABLE COMPONENTS                  ONE SCALAR PER LEGAL OPTION
 [relative logit] [skip] [run ×5] [content ×48] [graph ×10]
        └─ 65 fields → Linear(48) → SiLU → Linear(1) → d_D (draft)
 [relative logit] [state ×11] [kind ×5] [preview ×11] [effects ×6]
        └─ 34 fields → Linear(48) → SiLU → Linear(1) → d_T (turn)

 FROZEN     g = directed graph bias     w·v = numeric choice projection
 TRAINING   Run or fight events → Independent rule scorer → paired returns
            Option scores + paired returns → rank loss + shift penalty
~~~

Each decision uses one shared block and one private block. Both heroes share all parameters. Each new scorer uses the same weights across legal actions within its route. The draft scorer has 3,216 parameters and the turn scorer has 1,728. The [graph](spirejoy/knowledge/README.md) supplies ten fields to the draft scorer and a fixed bias of 1.2 times forward need plus 0.8 times reverse supply. Missing relations contribute zero. The graph targets 0.115.0 and the simulator targets 0.111.0.

## Training

The strict reference uses 2,048 PPO episodes with half the rule score, then 2,048 with half the sum of the rule score and full victory. No victories occurred during this training. The separate assisted parent includes encounter and act progress, battle practice and simulated action comparisons. The training budgets differ. All weights originate in our own scratch runs. Training excludes human actions, ratings and video. Rewards exclude individual card preferences, agreement with the graph, skips, deck size and remaining HP.

The [rule model](spirejoy/joyrm/settled30.py) averages battle scores over the full run including the last defeat. It assigns 35% to effective burst, 30% to resource links with realized effects, 20% to productive draws and 15% to reuse. This proxy has no human calibration.

[Offline training](spirejoy/g45_train.py) uses 12,365 combat menus with two continuations per action and 3,072 archived draft menus with four. It ranks pairs only when every sampled continuation agrees. The loss on final logits includes a quadratic penalty on centered changes from the parent. Combat utility combines 50% encounter victory, 18% battle score and 32% capped turn effects from actual damage, blocked attacks and immediate clears. Draft utility combines half the sum of run score and victory, up to 0.5 for cleared fights and up to 0.5 for acts completed. Each new scorer trains separately for 20 epochs, then runs alongside the frozen towers.

## A10 evaluation

Entries show Act I clears per 1,000 starts, mean floor and mean rule score. The policy samples at temperature one without search. The pure victory, joy and strict references share the evaluation openings. The assisted variants share the same starting actor.

| Policy | Ironclad | Silent |
| --- | --- | --- |
| win45 | 0 · 1.901 · 0.0851 | 0 · 1.574 · 0.0816 |
| joy45 | 0 · 5.864 · 0.1290 | 0 · 5.693 · 0.1508 |
| strict45 | 2 · 6.897 · 0.1517 | 0 · 6.388 · 0.1838 |
| parent45 | 68 · 11.417 · 0.1927 | 18 · 9.457 · 0.2211 |
| turn45 | 75 · 11.844 · 0.1979 | 40 · 10.722 · 0.2334 |
| draft45 | 66 · 11.503 · 0.1970 | 16 · 9.613 · 0.2300 |
| joint45 | 78 · 11.937 · 0.2031 | 37 · 10.645 · 0.2413 |
| off45 | 71 · 11.893 · 0.2031 | 41 · 10.678 · 0.2418 |
| zeroInput45 | 81 · 11.900 · 0.2031 | 38 · 10.683 · 0.2408 |
| heavy45 | 85 · 11.890 · 0.2032 | 37 · 10.559 · 0.2391 |
| combinedBlind45 | 82 · 11.973 · 0.2038 | 40 · 10.719 · 0.2413 |

Turning off both graph paths changes at least one draft in 517 of 2,000 paired runs. With fixed weights, zeroing only the graph fields in the new scorer changes 439. Quadrupling the explicit bias changes 1,003. On fixed menus with unequal graph bonuses, the learned response offsets roughly 34% of the mean explicit effect for Ironclad and 61% for Silent. These are changes in expected graph bonus. The experiments do not establish a reliable gain in run outcomes from using the graph.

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
uv run --locked python g45_build.py
uv run --locked python g45_runner.py
for split in pilot train panel; do
  uv run --locked python g45_data.py "$split" 8
done
for route in turn draft; do
  uv run --locked --with torch python g45_train.py train "$route"
done
uv run --locked python g45_eval.py 8 win45 joy45 strict45 parent45 turn45 mixed45 clear45 relative45 draft45 blind45 shift45 joint45 off45 combinedBlind45
uv run --locked python g45_scale.py 8
for check in fixed graph finish recheck; do
  uv run --locked --with torch python "g45_${check}.py"
done
uv run --locked python g45_report.py
uv run --locked python g45_release.py
~~~

The local Apple Silicon kit at `spirejoy/runs/g45/Scratch45.zip` contains an offline CPU runner, weights, a separate scorer and a guide. Extract the archive and follow `START.md`. The package checks a replay for both heroes under every exported configuration.
