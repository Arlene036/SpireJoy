# SpireJoy · Scratch 47

A shared Ironclad and Silent policy for A10, a directed knowledge graph and a separate rule model. All policy weights originate from random initialization in this project. The offline kit uses `carry47`, an exploratory combination that retains the reference take probability. It does not update the live advisor.

**Result** — No complete wins. On 1,000 fresh openings per hero the prespecified joint policy cleared Act I 50 times for Ironclad and 17 for Silent. The assisted reference cleared it 74 and 20 times. Retaining its take probability while updating the card ranking and boss policy gave 89 and 25. These are early progression counts. The share of satisfying wins is undefined.

[Architecture, results and community pick rates](spirejoy/GRAPH47.md) · [Protocol](spirejoy/GRAPH47_PLAN.md) · [Initial evaluation](spirejoy/results/graph47-initial.json) · [Replication](spirejoy/results/graph47.json) · [Fixed states](spirejoy/results/graph47-fixed.json) · [Take decisions](spirejoy/results/graph47-gate.json) · [Calibration](spirejoy/results/graph47-calibration.json)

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
         |          DRAFT DETAIL            + tactical d_T     + numeric w·v
         |                |                  + boss d_B*           |
    Legal softmax         |                  Legal softmax     Legal softmax
                          |
 [card 1] [card 2] [card 3] [skip]   Each card has the following fields
 [relative logit] [skip flag] [run ×5] [content ×48] [graph slots ×10]
              |                         |                     |
           Rank MLP*                 Take MLP*             Reference MLP
           zero graph slots          zero graph slots       real graph slots
              |                         |                     |
     r = z_D + rank score             score t        v = z_D + g + ref score
         /               \               |                     |
 softmax(r + γg)     softmax(r) · t = u_new     u_ref = logsumexp(v_cards) − v_skip
         |                               |                     |
         |                           Choose u_new or u_ref by experiment
         |                                         |
 P(card | take)                          P(take) = sigmoid(u)
         |                                         |
         +--------- P(card) = P(take) × P(card | take)
                    P(skip) = 1 − P(take)

 Draft MLP      65 → Linear(48) → SiLU → Linear(1)
 Combat MLP     [relative logit] [state ×11] [action ×5] [preview ×11] [effect ×6]
                34 → Linear(48) → SiLU → Linear(1)
 * trained in this study. Boss correction applies only to boss turn actions.
   γ is learned with the ranker. g is derived from the directed graph.
   Episode scoring uses combat events only. There is no human action target.
~~~

Each decision uses one shared block and one specialized block. The two heroes share the policy. A conditional ranker compares cards and a separate gate decides whether to take a card. The card and skip probabilities above assume there is no other action. Additional actions retain their probability mass. Forced menus use only the ranker.

The [graph](spirejoy/knowledge/README.md) targets 0.115.0 and the simulator targets 0.111.0. Missing edges supply zero. The explicit bias g weighs forward need by 1.2 and reverse supply by 0.8. The learned coefficient γ reached 0.05006. Setting it to 4 changed the preferred card on 41 of 141 Ironclad and 30 of 83 Silent menus where the graph distinguished cards. The reference gate can still use graph features. Turning off the explicit conditional bias alone leaves that path active.

## Training and reward

The strict PPO control starts both towers from random weights. Its first 2,048 episodes use 0.5 J. The next 2,048 use 0.5 (J + W), where W denotes a full win. That stage saw zero wins. The separate win-only control saw none in 6,144 episodes. The assisted policy has additional self-play, encounter progress and fork training, so training budgets differ.

The [independent rule model](spirejoy/joyrm/settled30.py) averages combat evidence across the run including the last defeat. It assigns 35% to effective burst, 30% to resource links, 20% to productive draws and 15% to reuse. J has no human calibration. Training excludes human actions, ratings, videos and the original author's checkpoints. Rewards exclude named card preferences, graph compliance, deck size, skips and remaining HP.

The [training code](spirejoy/g47_train.py) freezes the Transformer backbones and fits the new scorers separately before composing them. Each scorer uses Adam for 20 epochs. Four paired continuations cover all 12,319 options from 3,072 draft menus. The return combines 0.5 (W + J) with 0.05 per fight won up to ten and 0.25 per act cleared up to two. Consistent card comparisons train the ranker. Clipped positive and negative margins against skipping train the gate. A separate 10,800 boss decisions cover 49,502 options with two simulations each. The boss objective uses 55% encounter victory, 20% combat rule score and 25% effective damage divided by damage plus 100.

## A10 replication

Each entry gives Act I clears out of 1,000, mean final floor and mean rule score. All policies share openings. Actions are sampled without search or retries. The primary comparison is joint47 versus parent47. The carry variants and the low temperature tests are exploratory. Combat temperature is 0.45 in low temperature tests and 1 elsewhere.

| Configuration | Ironclad | Silent |
| --- | --- | --- |
| win47 | 0 · 1.953 · 0.0848 | 0 · 1.588 · 0.0831 |
| joy47 | 0 · 6.033 · 0.1300 | 1 · 5.779 · 0.1544 |
| strict47 | 1 · 7.025 · 0.1534 | 0 · 6.416 · 0.1873 |
| parent47 | 74 · 12.179 · 0.2070 | 20 · 10.586 · 0.2413 |
| rank47 | 82 · 12.157 · 0.2083 | 22 · 10.667 · 0.2445 |
| gate47 | 38 · 10.935 · 0.1820 | 16 · 9.860 · 0.2179 |
| draft47 | 43 · 10.980 · 0.1836 | 20 · 9.859 · 0.2194 |
| boss47 | 84 · 12.212 · 0.2072 | 21 · 10.618 · 0.2421 |
| joint47 | 50 · 11.008 · 0.1839 | 17 · 9.843 · 0.2195 |
| off47 | 51 · 11.003 · 0.1838 | 17 · 9.843 · 0.2195 |
| unit47 | 48 · 11.012 · 0.1844 | 17 · 9.860 · 0.2202 |
| heavy47 | 47 · 11.020 · 0.1843 | 19 · 9.803 · 0.2196 |
| clear47 | 49 · 11.011 · 0.1835 | 16 · 9.849 · 0.2195 |
| coolBase47 | 96 · 12.403 · 0.2074 | 36 · 10.854 · 0.2485 |
| cool47 | 42 · 10.996 · 0.1830 | 9 · 10.051 · 0.2217 |
| carry47 | 89 · 12.219 · 0.2083 | 25 · 10.681 · 0.2451 |
| carryOff47 | 88 · 12.203 · 0.2080 | 24 · 10.658 · 0.2450 |
| carryUnit47 | 90 · 12.386 · 0.2097 | 22 · 10.643 · 0.2459 |
| carryHeavy47 | 88 · 12.385 · 0.2102 | 26 · 10.631 · 0.2461 |
| carryCool47 | 98 · 12.560 · 0.2116 | 33 · 10.963 · 0.2510 |

A follow-up test matched the mean probability of taking a card on 3,030 training menus. Constant, state-dependent and sharpened gates cleared Act I 81, 84 and 85 times for Ironclad and 21, 20 and 22 times for Silent. Paired intervals include zero for both differences from a constant gate. These findings do not establish reliable stopping behavior.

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
uv run --locked --with torch python g47_calibrate.py 5
uv run --locked python g47_release.py
~~~

The first run above writes `results/graph47-reproduced.json` for comparison with the archived initial study. The second writes `results/graph47.json` for the independent replication. The published results keep source hashes from their respective runs. Extract the local Apple Silicon kit at `spirejoy/runs/g47/Scratch47.zip` and follow `START.md`. Packaging replays one opening per hero and configuration, including the three calibration probes.
