# SpireJoy · Scratch 46

SpireJoy trains an A10 policy for Ironclad and Silent from random initialization. A directed graph describes interactions in the deck. An independent rule model scores what happened during combat. The local CPU kit defaults to `paired46`. It leaves the live advisor unchanged.

**Result** — No full wins in 1,000 paired starts per hero for any of the 15 configurations. With the same combat policy, switching the source of the draft targets changed Act I clears from 94 to 90 for Ironclad and from 30 to 30 for Silent. The rule score increased slightly. No human satisfaction estimate is available.

[Full report and community pick rates](spirejoy/GRAPH46.md) · [Protocol](spirejoy/GRAPH46_PLAN.md) · [Paired games](spirejoy/results/graph46.json) · [Counterfactuals](spirejoy/results/graph46-draft.json) · [Graph intervention](spirejoy/results/graph46-scale.json) · [Card versus skip](spirejoy/results/graph46-opportunity.json)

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

 RESIDUAL SCORERS                      ONE SCALAR PER LEGAL OPTION
 [relative logit] [skip] [run ×5] [content ×48] [graph ×10]
        └─ 65 fields → Linear(48) → SiLU → Linear(1) → d_D (draft, trained)
 [relative logit] [state ×11] [kind ×5] [preview ×11] [effects ×6]
        └─ 34 fields → Linear(48) → SiLU → Linear(1) → d_T (turn, frozen)

 FROZEN     g = directed graph bias     w·v = numeric choice projection
 TRAINING ONLY  Same draft menu, all legal actions including skip
                Original or updated combat actor → simulated outcomes
                Independent rule model + progress → paired return
                Draft logits → within-menu ranking loss + shift penalty
~~~

Each decision uses one shared block and one private block. Both heroes share all parameters. Each new scorer uses the same weights across legal actions within its route. The draft scorer has 3,216 parameters and the turn scorer has 1,728. The [graph](spirejoy/knowledge/README.md) supplies ten fields to the draft scorer and a fixed bias of 1.2 times forward need plus 0.8 times reverse supply. Missing relations contribute zero. The graph targets 0.115.0 and the simulator targets 0.111.0.

## Training

The strict reference uses 2,048 PPO episodes with half the rule score, then 2,048 with half the sum of the rule score and full victory. No victories occurred during this training. The separate assisted parent includes encounter and act progress, battle practice and simulated action comparisons. The training budgets differ. All weights originate in our own scratch runs. Training excludes human actions, ratings and video. Rewards exclude individual card preferences, agreement with the graph, skips, deck size and remaining HP.

The [rule model](spirejoy/joyrm/settled30.py) averages battle scores over the full run including the last defeat. It assigns 35% to effective burst, 30% to resource links with realized effects, 20% to productive draws and 15% to reuse. This proxy has no human calibration.

[Draft training](spirejoy/g46_train.py) freezes both towers and the tactical scorer. It replays 3,072 draft states with all 12,319 legal actions, including skips. Four paired streams per action share the initial simulator state. Combat policies vary while the continuation build policy stays fixed. The score is half the sum of full victory and the rule score, plus 0.05 per fight cleared up to ten and 0.25 per act cleared up to two. Ranking requires agreement across all four streams. A penalty on centered logit changes limits the correction. The main comparison trains each 3,216-parameter draft scorer for 20 epochs from the same initialization.

## A10 evaluation

The table shows Act I clears out of 1,000, mean terminal floor and mean rule score. We sample actions at unit temperature without search or retries. Every configuration uses the same 1,000 new openings per hero. The rows share starts.

| Model | Ironclad | Silent |
| --- | --- | --- |
| win46 | 0 · 1.975 · 0.0861 | 0 · 1.495 · 0.0809 |
| joy46 | 0 · 6.039 · 0.1305 | 1 · 5.725 · 0.1483 |
| strict46 | 4 · 7.014 · 0.1519 | 0 · 6.404 · 0.1828 |
| start46 | 78 · 12.117 · 0.1985 | 31 · 10.792 · 0.2320 |
| oldBoth46 | 64 · 11.213 · 0.1957 | 15 · 9.513 · 0.2273 |
| newOld46 | 62 · 11.157 · 0.1978 | 16 · 9.555 · 0.2311 |
| control46 | 94 · 12.191 · 0.2062 | 30 · 10.696 · 0.2405 |
| paired46 | 90 · 12.208 · 0.2077 | 30 · 10.748 · 0.2456 |
| blend46 | 92 · 12.265 · 0.2069 | 30 · 10.737 · 0.2424 |
| blind46 | 81 · 12.161 · 0.2099 | 31 · 10.728 · 0.2477 |
| off46 | 88 · 12.213 · 0.2079 | 33 · 10.801 · 0.2467 |
| prior46 | 83 · 12.177 · 0.2092 | 30 · 10.754 · 0.2479 |
| heavy46 | 82 · 11.979 · 0.2077 | 26 · 10.683 · 0.2475 |
| finishControl46 | 98 · 12.153 · 0.2077 | 26 · 10.448 · 0.2392 |
| finish46 | 96 · 12.243 · 0.2103 | 33 · 10.586 · 0.2444 |

On a separate panel, the learned correction more than offsets the graph bias on average where the graph distinguishes actions. Removing both graph channels changes the top choice on 19 of 256 Ironclad and 5 of 256 Silent menus. Graph scaling and the alternate finishing objective are exploratory. No run reached a full victory, so the fraction of wins with strong builds is undefined.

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
uv run --locked python g46_release.py
~~~

Extract the local Apple Silicon kit at `spirejoy/runs/g46/Scratch46.zip` and follow `START.md`. It includes CPU inference, trained weights and the separate rule model. Packaging verifies one saved game per hero and configuration.
