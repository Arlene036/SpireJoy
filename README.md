# SpireJoy · Scratch 48

A shared A10 policy for Ironclad and Silent, a directed knowledge graph for drafting and an independent rule model for completed runs. All learned weights originate from random initialization in this project. The offline kit defaults to the self-trained reference, `parent48`. It leaves the live advisor unchanged.

**No configuration won a full run.** The joint policy cleared Act I in 45/1,000 Ironclad and 15/1,000 Silent runs. The reference cleared it in 84 and 26. The fraction of wins rated as highlights is undefined.

[Architecture, results and community pick rates](spirejoy/GRAPH48.md) · [Protocol](spirejoy/GRAPH48_PLAN.md) · [Paired results](spirejoy/results/graph48.json) · [Fixed decisions](spirejoy/results/graph48-fixed.json) · [Independent follow-up](spirejoy/results/graph48-followup.json)

## Policy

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
        z_B              z_D                     z_T             z_C
         |                |                        |               |
    + route MLP*      see below             + tactics MLP     + choice score
    map or camp                             + boss MLP if boss     |
         |                                  + combat MLP*          |
    Legal softmax                           Legal softmax     Legal softmax

    DRAFT    input for each card or skip
       [relative logit] [skip flag] [run ×5] [normalized content ×48]
               |                                |
       [graph slots set to 0]          [10 directed graph fields]
               |                                |
       rank MLP + z_D + γg              reference MLP + z_D + g
               |                                |
       softmax over cards                 log odds of taking
               |                                |
          P(card | take)      ------>   + acceptance MLP*  →  sigmoid
               |                                |
               +------ multiply by P(take) -----+    P(skip) = 1 − P(take)

    * Route     [logit] [run ×14] [path ×8] [room ×11] [camp ×9]         43
    * Combat    [logit] [state ×11] [action ×5] [preview ×11] [effect ×6]
                [max over other options ×7] [menu mean ×7]                48
    * Accept    [run ×14] [rank statistics ×4] [graph mean/max ×20]      38
      Each new head   input → Linear(48) → SiLU → Linear(1, no bias)
      Frozen policy + selected heads → legal sampling → full trajectory
      Independent JoyRM reads completed combat events only.
~~~

Both characters use the same weights. Each decision runs one shared block and one specialist block. The build, draft, turn and in-combat choice routes use frozen self-trained checkpoints. The new heads train separately on complete simulation forks. The asterisks identify these heads. Menus with additional alternatives preserve their total probability outside the card and skip group.

The [graph](spirejoy/knowledge/README.md) targets 0.115.0 and the simulator targets 0.111.0. Missing edges supply zero. The explicit score g weighs a forward need by 1.2 and reverse supply by 0.8. A learned coefficient of 0.05006 changed the top card on 1 of 224 menus with nonuniform graph scores. Increasing it to 4 changed 71 of 224. A zero coefficient still allows both acceptance paths to use graph features. Paired intervals for the effect of raising this coefficient from 0 to 4 on Act I clears include zero for both characters.

## Training and reward

The strict PPO control starts both towers at random weights. Its first 2,048 episodes use 0.5 J and the next 2,048 use 0.5 (J + W), where W denotes a full win. No training run activated W. The win-only control saw zero wins in 6,144 episodes. The assisted policy has additional self-play, combat training and progress objectives. Budgets differ.

[JoyRM](spirejoy/joyrm/settled30.py) averages event evidence over fights, including the last defeat. The score combines effective burst (35%), resource chains (30%), productive draws (20%) and reuse (15%). It is an uncalibrated proxy. Training excludes human actions, ratings, videos and author checkpoints. Rewards exclude specific card preferences, graph compliance, deck size, skips and remaining HP.

The [collector](spirejoy/g48_data.py) sampled 3,023 decisions from 3,072 runs. It replayed the original action to completion and branched all 13,347 legal alternatives twice. Only one decision came from Act III. The [combat and route objectives](spirejoy/g48_train.py) rank options with consistent paired advantages. The long return combines the strict objective with progress through encounters and acts. The [draft gate](spirejoy/g48_gate.py) regresses the cross-fitted expected return of taking a card relative to skipping. The [follow-up](spirejoy/g48_trust.py) fits a return-weighted parent distribution with KL divergence.

## A10 evaluation

Each column reports Act I clears, mean terminal floor and mean J on the same 1,000 starts per character. Each policy samples once per start. No retries or lookahead.

| Configuration | Ironclad | Silent |
| --- | --- | --- |
| win48 | 0 · 1.979 · 0.0849 | 0 · 1.621 · 0.0809 |
| joy48 | 0 · 6.066 · 0.1306 | 0 · 5.706 · 0.1527 |
| strict48 | 2 · 7.030 · 0.1509 | 0 · 6.384 · 0.1858 |
| parent48 | 84 · 12.560 · 0.2131 | 26 · 10.643 · 0.2471 |
| combat48 | 53 · 11.328 · 0.2014 | 17 · 9.660 · 0.2343 |
| short48 | 81 · 12.292 · 0.2135 | 24 · 10.531 · 0.2495 |
| route48 | 74 · 12.527 · 0.2109 | 31 · 11.335 · 0.2522 |
| accept48 | 86 · 12.607 · 0.2139 | 24 · 10.669 · 0.2475 |
| joint48 | 45 · 11.466 · 0.2024 | 15 · 10.346 · 0.2402 |
| noGate48 | 49 · 11.475 · 0.2020 | 15 · 10.349 · 0.2402 |
| near48 | 79 · 12.614 · 0.2131 | 17 · 11.377 · 0.2585 |
| heavy48 | 56 · 11.562 · 0.2031 | 16 · 10.255 · 0.2407 |
| off48 | 46 · 11.469 · 0.2022 | 15 · 10.353 · 0.2400 |
| cold48 | 79 · 12.678 · 0.2159 | 24 · 11.466 · 0.2609 |
| coldRef48 | 86 · 12.566 · 0.2120 | 44 · 11.020 · 0.2512 |

On a separate set of 1,000 starts per character, the constrained update recovered 35 Ironclad and 16 Silent Act I clears relative to the unconstrained combat update. Differences from the reference were −12 and 0, with paired intervals spanning zero.

| Configuration | Ironclad | Silent |
| --- | --- | --- |
| combat48 | 44 · 11.067 · 0.1977 | 15 · 9.813 · 0.2331 |
| parent48 | 91 · 12.203 · 0.2104 | 31 · 10.694 · 0.2467 |
| trust48 | 79 · 12.130 · 0.2098 | 31 · 10.798 · 0.2478 |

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

# Train the paired draft heads and the alternate combat control
uv run --locked python g46_build.py
for split in pilot train panel; do
  uv run --locked python g46_data.py "$split" 7
done
uv run --locked --with torch python g46_tactics.py
uv run --locked --with torch python g46_train.py train
uv run --locked python g46_eval.py 8 win46 joy46 strict46 start46 oldBoth46 newOld46 control46 paired46 blend46 blind46 off46 finishControl46 finish46
uv run --locked python g46_probes.py 6
for check in diagnose fixed opportunity scale gradient; do
  uv run --locked --with torch python "g46_${check}.py"
done
uv run --locked python g46_report.py

# Train and evaluate conditional drafting and boss combat
uv run --locked python g47_lesson.py
uv run --locked python g47_runner.py
for split in pilot train panel; do
  uv run --locked python g47_data.py "$split" 8
done
for part in draft combat; do
  uv run --locked --with torch python g47_train.py "$part"
done
uv run --locked --with torch python g47_fixed.py
uv run --locked --with torch python g47_gate_audit.py
for original in 1 0; do
  export GRAPH47_ORIGINAL="$original"
  uv run --locked python g47_eval.py 10 parent47 rank47 boss47 joint47 gate47 draft47 win47 joy47 strict47 off47 unit47 heavy47 clear47 cool47 coolBase47
  uv run --locked python g47_probes.py 10
  uv run --locked python g47_report.py
done
unset GRAPH47_ORIGINAL

# Train on complete action forks and evaluate each policy
uv run --locked python g48_branch.py
uv run --locked python g48_runner.py
for split in pilot train panel; do
  uv run --locked python g48_data.py "$split" 9
done
for part in train gate check; do
  uv run --locked --with torch python "g48_${part}.py"
done
uv run --locked python g48_eval.py 9 win48 joy48 strict48 parent48 combat48 short48 route48 accept48 joint48 noGate48 near48 heavy48 off48 cold48 coldRef48
uv run --locked python g48_report.py

# Refit the combat distribution and run fresh paired openings
uv run --locked --with torch python g48_trust.py
uv run --locked --with torch python g48_fixed.py
uv run --locked python g48_followup.py 5
uv run --locked python g48_release.py
~~~

Extract the local Apple Silicon kit at `spirejoy/runs/g48/Scratch48.zip` and follow `START.md`. Packaging replays one opening per character and configuration after extraction. Only code and aggregate results are published.
