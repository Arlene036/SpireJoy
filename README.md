# SpireJoy · Scratch 49

A research policy for Ironclad and Silent at A10. Both characters use the same draft and combat towers. The policy, the directed graph and the independent terminal reward model run locally. All learned weights trace back to random initialization in this project. The offline kit defaults to the self-trained reference `ref49`. The live advisor is unchanged.

**No full wins.** Across 1,000 paired starts per character, the joint policy cleared Act I 93 times as Ironclad and 22 times as Silent. The reference cleared it 94 and 25 times. The fraction of wins rated as highlights is undefined.

[Architecture and results](spirejoy/GRAPH49.md) · [Protocol](spirejoy/GRAPH49_PLAN.md) · [Paired estimates](spirejoy/results/graph49.json) · [Graph knockout](spirejoy/results/graph49-ablation.json) · [Card diagnostics](spirejoy/results/graph49-menus.json) · [Replication](spirejoy/results/graph49-followup.json)

## Architecture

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
             Two paths read the same public decision
                    /                                      \
    FROZEN SELF-PLAY POLICY                      TRAINABLE RESIDUAL
    build / draft / turn / choice              Shared embedding, width 32
    self-attention + separate heads             Shared Transformer block 1
    draft rank + take probability*                        |
    tactical + boss corrections                  +-------+--------+
                      |                          |                |
                      |                    Draft tower       Turn tower
                      |                   [option i] + eᵢ L       |
                      |                   Build block 2B     Combat block 2T
                      |                          |                |
                      |                      RMSNorm           RMSNorm
                      |                   [option i] [state] [kind i]
                      |                          |                |
                      |                     draft head        turn head
                      |                          +--------+-------+
             z_ref (turn T=0.45)                          |
                      +----------------------  2 tanh(scoreᵢ / 2)
                                        |
                             Legal softmax → sample

    Each block    U = RMSNorm(X)                       2 heads × 16
                  Q = U Wq      K = U Wk      V = U Wv
                  Y = X + SelfAttention(Q,K,V)
                  H = Y + SwiGLU(RMSNorm(Y))           32 → 80 → 32

    * Directed graph    [ordered deck] + [option i] → eᵢ (10 numbers)
      Frozen path       eᵢ affects take odds and card rank
      Residual path     L (10 × 32) projects eᵢ into the option token

    TRAIN ONLY    All legal actions × two paired continuations
                  Completed event logs → independent JoyRM → J
                  J + phase terms → paired targets → centered MSE
                  One optimizer step updates both towers and block 1
~~~

The [residual](spirejoy/g49_train.py) contains 210,140 parameters, including ten frozen zero coefficients. The last layers start at zero. The reference handles routing, resource decisions and secondary combat choices. The default joint arm changes reward drafts and turn actions from the first boss onwards, with drafts active throughout the run. The [graph](spirejoy/knowledge/README.md) maps ordered holdings and offer context into ten features per candidate. It targets v0.115.0 while the simulator uses v0.111.0.

## Training

The independent [event model](spirejoy/joyrm/settled30.py) averages scores over all fights at episode end, including a terminal defeat. Each term is capped at one. It tracks peak effective damage in a turn, realized resource links, productive extra draws and supported reuse.

$$
J=\operatorname{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b)
$$

The strict PPO control uses 2,048 episodes at $0.5J$ and 2,048 at $0.5(J+W)$, with $W$ reserved for a full win. Both stages use the same self-trained lineage. Win-only PPO starts at the same random initialization and receives no positive return in 6,144 episodes. The assisted reference has additional training, including progress and combat objectives. These budgets differ.

[Self-play screening](spirejoy/g49_bank.py) used 6,144 natural training starts. The [collector](spirejoy/g49_data.py) replayed the observed outcome and tried every legal action at 2,670 sampled decisions with two matched continuations each. None of 24,146 continuations won. Only seven menus came from Act III. A separate diagnostic panel contains 581 menus.

One optimizer updates the new draft and turn towers jointly on frozen self-play forks. Both arms train on the joy objective for six epochs, with a tensor equality check before the next six epochs. The strict continuation adds full wins. The assisted continuation also credits fight and act progress and local combat results. Consistent paired return differences form centered regression targets. The [loss and phase definitions](spirejoy/GRAPH49.md) specify each term. There are no human decision labels, pretrained champion weights, named-card bonuses or rewards for graph agreement, skipping, small decks or remaining HP.

## Evaluation

Each row uses the same 1,000 A10 starts per character, one attempt each. J includes losses. Human enjoyment has not been calibrated.

| Arm | Ironclad-I | Silent-I | Ironclad-II | Silent-II | Wins | Ironclad-J | Silent-J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| win49 | 0 | 0 | 0 | 0 | 0/2000 | 0.08461 | 0.08272 |
| pre49 | 0 | 0 | 0 | 0 | 0/2000 | 0.13429 | 0.16110 |
| strict49 | 1 | 1 | 0 | 0 | 0/2000 | 0.15522 | 0.18369 |
| ref49 | 94 | 25 | 1 | 0 | 0/2000 | 0.21226 | 0.25214 |
| joy49 | 93 | 22 | 0 | 0 | 0/2000 | 0.21488 | 0.25609 |
| two49 | 98 | 22 | 0 | 0 | 0/2000 | 0.21528 | 0.25598 |
| joint49 | 93 | 22 | 0 | 0 | 0/2000 | 0.21385 | 0.25441 |
| early49 | 103 | 25 | 0 | 0 | 0/2000 | 0.21360 | 0.25525 |
| draft49 | 93 | 21 | 1 | 0 | 0/2000 | 0.21391 | 0.25416 |
| once49 | 93 | 26 | 1 | 0 | 0/2000 | 0.21214 | 0.25222 |
| boss49 | 97 | 25 | 0 | 0 | 0/2000 | 0.21210 | 0.25233 |
| turn49 | 97 | 25 | 0 | 0 | 0/2000 | 0.21216 | 0.25240 |
| all49 | 98 | 32 | 1 | 0 | 0/2000 | 0.21219 | 0.25388 |
| blind49 | 92 | 22 | 0 | 0 | 0/2000 | 0.21348 | 0.25453 |
| loud49 | 94 | 23 | 0 | 0 | 0/2000 | 0.21411 | 0.25409 |
| x16_49 | 94 | 20 | 0 | 0 | 0/2000 | 0.21500 | 0.25386 |
| x64_49 | 98 | 20 | 0 | 0 | 0/2000 | 0.21496 | 0.25375 |
| strong49 | 98 | 27 | 1 | 0 | 0/2000 | 0.21410 | 0.25626 |

Disabling all graph inputs at inference changed at least one draft on 89 Ironclad and 42 Silent runs. Neither character gained net Act I clears. Scaling the new graph features 64-fold changed 230 and 168 runs relative to muting the new projection alone. Those experiments use different controls.

On 1,000 additional starts per character the reference cleared Act I 93 and 35 times. Using the combat correction throughout each run yielded 89 and 40 clears. Adding the new draft tower yielded 90 and 39. Paired 95% intervals for the differences in Act I clear rate include zero. Card frequencies are reported against a historical community sample for evaluation only.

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

# Collect natural A10 decisions and fit the joint residual
uv run --locked python g49_bank.py 10 panel train
uv run --locked python g49_branch.py
uv run --locked python g49_runner.py
uv run --locked python g49_data.py 9 panel train
uv run --locked --with torch python g49_train.py joint strict early
uv run --locked --with torch python g49_check.py
uv run --locked --with torch python g49_fixed.py
uv run --locked python g49_eval.py 10 ref49 win49 strict49 joint49 joy49 two49 early49 draft49 turn49 once49 boss49 all49 blind49 loud49 strong49
uv run --locked python g49_dose.py 4
uv run --locked python g49_pre.py 5
uv run --locked python g49_report.py
uv run --locked python g49_ablate.py 6
uv run --locked --with torch python g49_menu.py 9
uv run --locked python g49_followup.py 10
uv run --locked python g49_release.py
~~~

Extract the Apple Silicon kit at `spirejoy/runs/g49/Scratch49.zip` and follow `START.md`. Packaging checks one replay per character and configuration after extraction. Code and aggregate results are published. Raw sessions and weights stay local.
