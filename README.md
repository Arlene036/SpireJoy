# SpireJoy · Scratch 50

A shared Transformer policy for Ironclad and Silent at Ascension 10, with directed graph features and an independent terminal reward model. All policy weights originate from random initialization in this project. No champion checkpoint or human action labels enter training. The live advisor is unchanged.

**No policy cleared a full run.** On 1,000 paired starts per character, the turn proposal model cleared Act I 88 times as Ironclad and 32 as Silent. Its self-trained reference cleared it 88 and 33 times. The offline kit defaults to the reference. The proportion of wins rated as highlights is undefined.

[Research report and card tables](spirejoy/GRAPH50.md) · [Protocol](spirejoy/GRAPH50_PLAN.md) · [Training and results](spirejoy/results/graph50.json) · [Graph knockout](spirejoy/results/graph50-ablation.json) · [Gain sweep](spirejoy/results/graph50-gain.json) · [Independent follow-up](spirejoy/results/graph50-followup.json)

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

    TRAIN ONLY    Completed self-play log → independent JoyRM → J
                  Every legal action × two paired suffixes → target y
                  Offline turn trials → first-action target or action labels
                  Centered MSE + optional action CE → update both towers
    EVAL ONLY     Public state + graph → policy once, no trials or retries
~~~

The frozen self-play reference controls routing, shops, camps and secondary combat choices. The [trainable network](spirejoy/g50_train.py) adds bounded score corrections for reward drafts and regular turn actions. It has 210,140 parameters, including ten frozen coefficients. Both towers share the embedding and first block. The [graph](spirejoy/knowledge/README.md) represents the ordered deck and its relation to each offer. Its ten features influence the frozen ranker and the trainable draft tower separately. The simulator uses v0.111.0 and the graph targets v0.115.0.

## Training

The [rule model](spirejoy/joyrm/settled30.py) scores the completed episode, including the final fight in a loss. Each component is capped at one. The four components measure peak effective damage, realized resource chains, productive extra draws and supported reuse.

$$
J=\operatorname{mean}_b(0.35B_b+0.30C_b+0.20F_b+0.15E_b)
$$

The strict PPO control uses 2,048 episodes with $0.5J$ followed by 2,048 with $0.5(J+W)$, where $W$ requires a full win. Both stages observed zero full wins. The win-only control had zero advantages across 6,144 episodes. The reference has additional progress training. Budgets differ across these lineages.

The auxiliary training arms start from the same joy-only residual over that reference. They fit centered relative scores on 3,247 sampled decisions with 30,672 simulator continuations. The natural-only control uses 2,670 decisions. Each action gets two matched continuations. Auxiliary targets include progress and combat outcomes. The turn proposal arm replaces half the combat batch with single-turn score comparisons. A separate [matched study](spirejoy/GRAPH50_PROBE.md) uses simulator action labels on first or later decisions. The policy gets no explicit reward for graph agreement, named cards, skipping, deck size or remaining HP.

## Evaluation

The main study uses 24,000 episodes across twelve configurations. The independent follow-up uses 8,000 episodes on fresh starts. Within each study the same seeds and policy sampling temperatures apply to each arm. The turn model's mean rule score improved by 0.00250 and 0.00285 on the main set. The gains did not translate to full wins. Rule scores have no human satisfaction calibration.

| Policy | Ironclad-A1 | Silent-A1 | Ironclad-A2 | Silent-A2 | Wins/episodes | Ironclad-J | Silent-J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| win50 | 0 | 0 | 0 | 0 | 0/2000 | 0.08544 | 0.07855 |
| strict50 | 1 | 1 | 0 | 0 | 0/2000 | 0.15175 | 0.18661 |
| ref50 | 88 | 33 | 0 | 0 | 0/2000 | 0.20838 | 0.25055 |
| control50 | 83 | 30 | 2 | 0 | 0/2000 | 0.20979 | 0.25375 |
| reach50 | 86 | 30 | 0 | 0 | 0/2000 | 0.20887 | 0.25368 |
| local50 | 87 | 29 | 0 | 0 | 0/2000 | 0.20892 | 0.25467 |
| sequence50 | 88 | 32 | 0 | 0 | 0/2000 | 0.21088 | 0.25340 |
| turn50 | 92 | 29 | 0 | 0 | 0/2000 | 0.20909 | 0.25002 |
| blind50 | 86 | 32 | 0 | 0 | 0/2000 | 0.21103 | 0.25337 |
| heavy50 | 91 | 32 | 1 | 0 | 0/2000 | 0.21155 | 0.25286 |
| scale50 | 100 | 34 | 1 | 0 | 0/2000 | 0.21393 | 0.25503 |
| boost50 | 98 | 32 | 1 | 0 | 0/2000 | 0.21271 | 0.25798 |

A1 and A2 are act clears per 1,000 starts. J includes losses. Removing all inference graph signals changed at least one pick on 101 Ironclad and 40 Silent runs. Raising the explicit coefficient from 0.05006 to 4 changed 628 and 476 runs. Neither result establishes that the model learned how to play the resulting decks. On the diagnostic panel, privileged simulation benefited more from executing whole turns than from following just the first action. The score and action models run without that privilege at evaluation.

## Reproduction

Use the matching simulator, game data and [self-play prerequisites](spirejoy/GRAPH50_SETUP.md). Run from `spirejoy/` with fresh output directories. Training search, prefix replays and the diagnostic binary remain separate from the exported actor.

~~~sh
uv run --locked python g50_search.py
uv run --locked python g50_bank.py 8 train panel
uv run --locked python g50_extend.py build
uv run --locked python g50_extend.py 8
uv run --locked python g50_branch.py
uv run --locked python g50_data.py 8
uv run --locked --with torch python g50_train.py
uv run --locked --with torch python g50_check.py
uv run --locked --with torch python g50_fixed.py
uv run --locked python g50_eval.py 10 ref50 strict50 win50 reach50 sequence50 control50 local50 turn50 blind50 heavy50 scale50 boost50
uv run --locked python g50_report.py
uv run --locked --with torch python g50_menu.py 5
uv run --locked --with torch python g50_conflict.py
uv run --locked python g50_ablate.py 5
uv run --locked python g50_gain.py 6
uv run --locked python g50_use.py 10
uv run --locked python g50_handoff.py build
uv run --locked python g50_handoff.py 4
uv run --locked --with torch python g50_suffix.py
uv run --locked --with torch python g50_position.py
uv run --locked python g50_followup.py 8
uv run --locked python g50_release.py
~~~

The Apple Silicon kit is written to `spirejoy/runs/g50/Scratch50.zip`. Extract it and follow `START.md`. Packaging verifies a replay for each character with all 14 configurations. Code and aggregates are published. Weights, raw trajectories and binaries stay local.
