# Prerequisite self-play weights and data
Run inside `spirejoy/` with the matching local game data and simulator build trees. Generated engine builds, weight files and raw episodes remain local. To regenerate the self-play inputs in a prepared workspace with empty run outputs, use the commands below. These commands also run upstream validation experiments.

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
~~~
