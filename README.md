# SpireJoy · Scratch 61

SpireJoy trains one Ironclad and Silent policy from random weights. A directed graph modifies draft logits. An independent rule model scores combat events at the end of a run. Training uses simulator self-play only. It excludes pretrained champions, demonstration targets, named-card incentives and bonuses for health, deck size and skipping.

**A10 research policy.** The strict recipe uses 2,048 joy-only runs followed by 6,400 runs with joy and full-run victory. On 1,000 matched unseen starts per hero, Act 1 clears rose from 57 to 236 for Ironclad and from 25 to 97 for Silent. No training run or fork in the strict second stage finished the game. The victory term supplied zero advantage. The win-only control never updated, so it measures the starting policy with search.

Across 16 configurations, the only win was a Silent run using greedy selection and shrinkage alone. It scored 0.514 against the frozen Pulse threshold of 0.756. The extra value correction lowered mean J on both heroes versus continued PPO at unit temperature. No configuration met the highlight target.
**Drafting and execution diverged.** Both the strict actor and the actor with fourfold graph scores picked Master Planner on four of 23 offers. All four strict runs played it. The amplified-graph policy never played it despite legal opportunities in all four runs. The strict runs logged five later discard events across six fights that played the card, with no subsequent autoplay observed. The arms have different training histories, and their offers can occur in different states. The [execution audit](spirejoy/results/graph61-execution.json) is descriptive.

[Study, formulas and community picks](spirejoy/GRAPH61.md) · [Protocol](spirejoy/GRAPH61_PLAN.md) · [Results](spirejoy/results/graph61.json) · [Held-out branches](spirejoy/results/graph61-audit.json) · [Policy checks](spirejoy/results/graph61-validate.json) · [Card usage](spirejoy/results/graph61-usage.json)

[Stage comparison](spirejoy/results/graph61-stages.json) · [Training signals](spirejoy/results/graph61-exposure.json) · [Critic](spirejoy/results/graph61-critic.json) · [Transfer](spirejoy/results/graph61-transfer.json) · [Graph ablation](spirejoy/results/graph61-ablation.json) · [Win audit](spirejoy/results/graph61-wins.json)

## Policy

~~~text
PUBLIC TOKENS   One bracket = one token. Entity lists vary with the state.
 Build  [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
        [take C+] [take D] [take E] [skip]
 Combat [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice [combat entities ...] [discard Y] [discard Z]

      Per token  ID / kind / section / pooled IDs + numeric MLP
                 32 categorical fields, 210 numeric incl. 48 static
                       [x0] [x1] [x2] … [xn]   width 32
                                   |
                        Shared Transformer block 1
                    /                              \
           Build block 2B                    Combat block 2C
                RMSNorm                            RMSNorm
      [option_i, global, kind_i]         [option_i, global, kind_i]
           Build MLP → z_i                    Combat MLP → z_i
                    |                              |
         + 1.2 gap_i + 0.8 supply_i       + clip((Q_i − max Q)/12, −9, 0)
           draft offers only                  combat lookahead only
                    |                              |
        ÷ T_draft or T_other             ÷ T_combat
        softmax over legal options       softmax over legal options
           including skip                     including end turn

 Per block   U = RMSNorm(X)                     2 heads × 16
             Q = U Wq, K = U Wk, V = U Wv
             Y = X + SelfAttention(Q, K, V)
             H = Y + SwiGLU(RMSNorm(Y))          32 → 80 → 32


 TRAINING ONLY
   Stage 1   PPO on J/2                    2,048 runs
   Stage 2   PPO on (W + J)/2             6,400 runs    strict
             Alternate branch adds progress, then encounter credit.
   Final 32 batches of alternate branch
             PPO                PPO + flat          PPO + value
              |                      |                   |
          no auxiliary        shrink logits         shrink + Δ
                                                         |
                Frozen parent features [option] [kind] [option × state]
                    [hidden] [raw score] [graph or planner features]
                        |                           |
                 Draft ridge                  Combat ridge
                        |                           |
               Out-of-fold relative return per legal action
                   Two continuations per action, no gradients to parent

 INFERENCE   Use the trained actor above with graph and combat search.
             No value regression, future outcomes or JoyRM inputs.
~~~

The [model](spirejoy/g26_model.py) shares embeddings and one attention block. Each tower has a separate second block, normalization and legal-option head. Each head reads the option vector, global vector and option type. The two fixed score offsets are included in sampling and PPO probability recomputation.

**Draft.** For each candidate, an existing component can point to a missing role. A target role with $n$ existing copies gets a gap feature of $1/(1+n)$. In the opposite direction, a role with $m$ existing partners gives supply $m/(m+2)$. Each feature takes the maximum over matched relations or zero for no match. Only these two of ten graph coefficients are active. The graph targets v0.115.0 and the simulator v0.111.0. Some relations can be missing. Turning off the graph changed a draft decision in 621 Ironclad and 447 Silent runs at unit temperature. This measures direct influence during inference. Removing all ten graph fields from the training-only value regression and refitting changed its top choice on just 5/128 and 3/128 regular held-out draft menus. That test retains any graph effects already encoded in self-play data.

**Combat.** For each legal option, the planner samples three worlds consistent with visible information, tries four randomized one-turn continuations per world and averages the best score in each world. It scores effective damage, defense, cancelled threats, kills, potions spent and battle outcomes. Search stays active during pretraining.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) computes a terminal proxy. Each fight contributes four capped values. They measure peak effective damage per turn divided by 60, productive links in adjacent turns divided by 3, productive extra draws divided by 4 and distinct reused instances with support divided by 4. [Human playthroughs](spirejoy/HORIZON_VIDEO.md) motivate checks for resource recovery and delayed effects. No human enjoyment rating is inferred from a replay.

$$
J=\operatorname{mean}_{\text{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

[Pretraining](spirejoy/g56_train.py) masks full-run victory on primary and forked trajectories for 2,048 runs. The [strict route](spirejoy/g61_strict.py) uses another 6,400 runs of paired PPO with victory added to the proxy. The win-only control shares the same random initialization and uses the same graph and one-turn lookahead. The three formulas give the complete episode rewards for these comparisons.

$$
R_{\text{pre}}=J/2,\qquad R_{\text{strict}}=(J+W)/2,\qquad R_{\text{control}}=W
$$

The alternate training route adds $0.30 C_t$. With $f$ cleared encounters and $a$ cleared acts out of the first two, $t$ increases linearly from zero to one during the first 64 fine-tuning batches and remains one afterwards.

$$
C_t=(1-t)\min(1,f/4)+t(0.5\min(1,f/10)+0.25a)
$$

After 6,144 runs the alternate route adds [encounter credit](spirejoy/joyrm/combat60.py) to combat advantages and sets rollout temperatures to 0.30 in combat, 3.0 in drafting and 0.40 elsewhere. The prior for an encounter uses earlier batches from the same hero, act and room type with a single pseudo-win and pseudo-loss. The coefficient is 0.25. Each selected menu branches over all legal actions. Fork advantages subtract the old-policy expected return at the same menu. Other actions use the difference of paired self-play returns. The [PPO loss](spirejoy/g60_ppo.py) clips ratios to [0.8, 1.2], weights draft, other build and combat terms by 0.30, 0.15 and 0.55, and takes up to two Adam steps with a learning rate of 0.00065 per batch.

### Learning from rare actions

The [final 32 batches](spirejoy/g61_train.py) add 1,024 primary runs per arm to the same 7,424-run parent. The PPO arm continues training unchanged. Two alternatives add a separate regression step after PPO. The auxiliary pool costs an additional 13,370 continuations for 6,685 legal actions across 1,536 menus. Each menu has equal weight, shared equally across its actions.

Two [linear critics](spirejoy/g61_value.py) fit relative returns on frozen public features. One handles drafting and one combat. Ridge regularization is 0.004. Four folds keep every occurrence of an opening together. A held-out fold receives predictions only from the other three. Each action target averages two continuations. Combat labels include 0.25 times the result of the current encounter. The full-data critics are reserved for diagnosis.

For each legal action let $z^0_i$ denote its parent neural score and $q_i$ its out-of-fold relative return estimate. The [auxiliary loss](spirejoy/g61_aux.py) centers both the new scores and the targets within each menu before comparing them with a unit Huber loss.

$$
t_i=\alpha z_i^0+\mathrm{clip}(k q_i,-d,d).
$$

The draft parameters $(\alpha,k,d)$ are $(0.35,20,2)$ and the combat parameters are $(0.80,12,1.5)$. The matched shrinkage arm fixes $k=0$. Each step uses 32 menus per tower and a separate Adam optimizer at 0.0008. Graph and planner offsets stay outside this regression. Inference needs only the policy, graph and search.

## Independent evaluation

Every row uses the same 1,000 A10 openings per hero. The main actors use unit inference temperature. Greedy actors select the highest score. Act counts are cumulative. Mean J includes losses. Pulse counts proxy highlights among wins. Its conditional rate is undefined for zero wins. The results describe a single training initialization.

| Hero | Policy | Act 1 | Act 2 | Wins | Pulse wins | Skip rate | Mean J |
|---|---|---:|---:|---:|---:|---:|---:|
| Ironclad | Win only (`win`) | 24 | 1 | 0 | 0 | 19.61% | 0.1712 |
| Ironclad | Joy only (`pre`) | 57 | 1 | 0 | 0 | 0.94% | 0.1942 |
| Ironclad | Strict intermediate (`strict192`) | 183 | 0 | 0 | 0 | 0.01% | 0.2642 |
| Ironclad | Strict final (`strict`) | 236 | 7 | 0 | 0 | 0.31% | 0.2777 |
| Ironclad | Alternate parent (`base`) | 246 | 4 | 0 | 0 | 0.00% | 0.2600 |
| Ironclad | PPO continuation (`ppo`) | 239 | 9 | 0 | 0 | 0.01% | 0.2603 |
| Ironclad | Shrinkage (`flat`) | 199 | 3 | 0 | 0 | 0.67% | 0.2525 |
| Ironclad | Value correction (`full`) | 204 | 4 | 0 | 0 | 0.77% | 0.2504 |
| Ironclad | Value, graph off (`off`) | 199 | 4 | 0 | 0 | 1.16% | 0.2486 |
| Ironclad | Value, graph ×4 (`boost`) | 202 | 4 | 0 | 0 | 0.37% | 0.2468 |
| Ironclad | Win only, greedy (`topWin`) | 108 | 1 | 0 | 0 | 0.23% | 0.2053 |
| Ironclad | Parent, greedy (`topBase`) | 346 | 16 | 0 | 0 | 0.00% | 0.2811 |
| Ironclad | PPO, greedy (`topPPO`) | 328 | 11 | 0 | 0 | 0.00% | 0.2838 |
| Ironclad | Shrinkage, greedy (`topFlat`) | 367 | 16 | 0 | 0 | 0.00% | 0.3021 |
| Ironclad | Value, greedy (`greedy`) | 364 | 19 | 0 | 0 | 0.00% | 0.2928 |
| Ironclad | Value, graph ×4, greedy (`topBoost`) | 336 | 21 | 0 | 0 | 0.00% | 0.2824 |
| Silent | Win only (`win`) | 6 | 0 | 0 | 0 | 20.20% | 0.2002 |
| Silent | Joy only (`pre`) | 25 | 0 | 0 | 0 | 1.18% | 0.2365 |
| Silent | Strict intermediate (`strict192`) | 52 | 1 | 0 | 0 | 0.05% | 0.3153 |
| Silent | Strict final (`strict`) | 97 | 1 | 0 | 0 | 0.29% | 0.3290 |
| Silent | Alternate parent (`base`) | 87 | 1 | 0 | 0 | 0.03% | 0.3256 |
| Silent | PPO continuation (`ppo`) | 85 | 2 | 0 | 0 | 0.01% | 0.3279 |
| Silent | Shrinkage (`flat`) | 83 | 1 | 0 | 0 | 1.03% | 0.3088 |
| Silent | Value correction (`full`) | 72 | 2 | 0 | 0 | 0.83% | 0.3098 |
| Silent | Value, graph off (`off`) | 70 | 1 | 0 | 0 | 1.18% | 0.3049 |
| Silent | Value, graph ×4 (`boost`) | 65 | 1 | 0 | 0 | 0.56% | 0.3035 |
| Silent | Win only, greedy (`topWin`) | 65 | 1 | 0 | 0 | 0.05% | 0.2442 |
| Silent | Parent, greedy (`topBase`) | 175 | 5 | 0 | 0 | 0.00% | 0.3652 |
| Silent | PPO, greedy (`topPPO`) | 133 | 1 | 0 | 0 | 0.00% | 0.3553 |
| Silent | Shrinkage, greedy (`topFlat`) | 154 | 3 | 1 | 0 | 0.00% | 0.3654 |
| Silent | Value, greedy (`greedy`) | 174 | 2 | 0 | 0 | 0.00% | 0.3643 |
| Silent | Value, graph ×4, greedy (`topBoost`) | 150 | 3 | 0 | 0 | 0.00% | 0.3556 |

## Reproduction

Use the project's local simulator build trees and the locked environment inside `spirejoy/`. Start with fresh output directories. The prefix builder produces two blocks. Only the first enters the policies in this study. The isolated [event reader](spirejoy/g57_uid.py) uses instance IDs for overlapping plays.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py wide 3
for arm in victory strict course; do
  uv run --locked --with torch python g57_train.py "$arm" 3
done
for arm in victory strict course; do
  uv run --locked --with torch python g59_train.py "$arm" 2
done
uv run --locked python g60_mix.py
for arm in victory joint; do
  uv run --locked --with torch python g60_train.py "$arm" 2
done
uv run --locked python g61_play.py
uv run --locked python g61_bank.py fit 6
uv run --locked python g61_bank.py hold 3
uv run --locked --with torch python g61_value.py
for arm in victory ppo flat value; do
  uv run --locked --with torch python g61_train.py "$arm" 2
done
uv run --locked --with torch python g61_strict.py 4
uv run --locked --with torch python g61_exposure.py
uv run --locked --with torch python g61_validate.py
uv run --locked --with torch python g61_audit.py
uv run --locked --with torch python g61_transfer.py
uv run --locked --with torch python g61_ablation.py
uv run --locked python g61_run.py 6 win base ppo flat full off boost topWin topBase topPPO topFlat greedy topBoost
uv run --locked python g61_stages.py 4 pre strict192 strict
uv run --locked --with torch python g61_stages.py merge
uv run --locked python g61_execution.py
uv run --locked python g61_history.py
uv run --locked python g61_wins.py
uv run --locked python g61_review.py 3 full base ppo flat
uv run --locked python g61_review.py merge
uv run --locked python g61_report.py
uv run --locked python g61_release.py
~~~

With local Chinese game labels installed, run `uv run --locked python g61_example.py` to inspect the Silent win turn by turn.

The local Apple Silicon macOS bundle is `spirejoy/runs/g61/Scratch61.zip`. Extract it and follow `START.md`. Select `--model strict` for the exact two-stage recipe or `--model full` for the experimental value correction. The packager verifies 32 replays after extraction. GitHub contains code and aggregate research results. No live advisor was updated.
