# SpireJoy · Scratch 109

Two small Transformer towers learn combat and deck construction for the Ironclad and the Silent in Slay the Spire 2. A directed knowledge graph changes how the policy ranks offered cards. A separate rule model evaluates observed battles at run end. Both heroes share weights. The project trains from random initialization without author policy weights, human gameplay decisions or player ratings.

**Research checkpoint.** Full cleared Act 2 on 6/1,000 Ironclad and 0/1,000 Silent starts. Local saw identical combat menus and cleared 10 and 1. The paired difference for Full was −0.4 percentage points for Ironclad and −0.1 for Silent. Neither arm won a full run. Across 26,000 attempts with 13 configurations there were no wins. The joyful share of wins is undefined. No live advisor was changed.

On held menus with graph distinctions, enabling the graph changed the leading card on 36/80 Ironclad and 32/80 Silent decisions. The unaided network showed no clear increase in agreement with graph rankings during fine-tuning. In natural Full runs, Master Planner was played in 3 of the 7 runs where it was picked. Corrosive Wave was used in 13 of 22 and the same instance was never observed being played twice in one battle after a pick.

[Chinese research report](spirejoy/GRAPH109.md) · [Experiment design](spirejoy/GRAPH109_PLAN.md) · [A10 results](spirejoy/results/graph109.json) · [Graph probes](spirejoy/results/graph109-audit.json) · [Card use](spirejoy/results/graph109-full-receipts.json)

## Architecture

~~~text
One bracket = one token. Build and Combat are separate decision snapshots.

 BUILD   [Run] [Boss] [Deck pool] [Relic pool] [Deck card × count] [Relic]
         [Deck card+] [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT  [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
         [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE  [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 State includes hero, act and contextual resources.
 Card tokens carry entity ID, location and available state such as upgrades.
 Take tokens also receive the matching deck multiplicity divided by five.

        Section + ID + categorical embeddings + optional pooled IDs
                                     +
        210 numeric fields and 48 static features per token
                   symlog → Linear(48) → SiLU → Linear(32)
                                     │
                  [x0] [x1] [x2] ... [xn]   width 32
                                     │
                   Shared Transformer block 1
                       ╱                           ╲
          Build Transformer block 2B       Combat Transformer block 2C
                       │                           │
                    RMSNorm                     RMSNorm
                       │                           │
         Score each legal build option     Score each legal combat action
               ╱             ╲                     │
        Take mass, skip    Rank cards        Search offset
              │            + graph bias            │
              │            softmax(T=.35)        softmax
              ╰──────────────┘                     │
            [P(A)] [P(B+)] [P(C)] [P(skip)]     [P(X)] [P(Y)] ...

 EACH BLOCK   U = RMSNorm(X)           Q = UWq    K = UWk    V = UWv
              Y = X + SelfAttention(Q,K,V)         two heads of width 16
              H = Y + SwiGLU(RMSNorm(Y))           32 → 80 → 32
 EACH HEAD    one logit per action, using the option, state and action kind
              score = wᵀ SiLU(Wo h_option + Ws h_state + Wk e_kind + b) + c

 MAP         [Run] [Boss] [Deck cards ...] [Relics ...] [Route A] [Route B]
 CAMP        [Run] [Boss] [Deck cards ...] [Relics ...] [Rest] [Smith] ...
               └─ Copy of the build encoder, blocks 1 + 2B and action head
                  Rank each legal option with paired simulated outcomes
                  Freeze this copy during joint updates on other decisions

 TRAINING     Paired self-play → joint PPO and legal-action ranking
              Draft forks → card ranking and relative value of stopping
              Assisted fight wins → teacher T=1.0 → full KL + play-only KL
              Each arm also fits 96 batches from fixed self-play
              16 fork menus every fourth replay update
                           │
              Search scores / 2 + optional paired correction
                           │
              Soft target → cross-entropy on combat logits
                           │
              Shared block + Combat block + Combat action head

 INDEPENDENT  [Battle 1] ... [Battle N] → effective burst, links, flow, reuse
 RULE JOYRM   One score J after the run. No policy weights or graph input.
              Batches 1–64       J / 2
              Batches 65–152    (J + run win) / 2
~~~

A decision passes through the shared block and its tower's second block. Self-attention uses the token states as the source of queries, keys and values. The action heads score all legal options. A separately fitted map and camp policy stays fixed during the final updates. The graph rescales probabilities within card offers using the current deck and directed supply and gap features. It preserves the total take probability, including when the graph is multiplied by four. The graph uses v0.115.0 content with the available simulator mappings for v0.111.0. Missing edges add no bias.

## Training and credit

The [rule-based JoyRM](spirejoy/joyrm/settled30.py) scores completed battles at the end of the run. It combines realized burst, resource links, productive extra draws and supported reuse. Each dimension is bounded by one. Defeats keep the joy term. Neither a card name, graph agreement, skipping, deck length nor remaining health earns a reward.

$$
J=\frac{\sum_{b=1}^N(.35 B_b+.30 L_b+.20 F_b+.15 E_b)}{\max(1,N)}
\qquad R_{1:64}=J/2 \qquad R_{65:152}=(J+W)/2
$$

The win indicator $W$ enters the terminal return at batch 65. Tactical search can evaluate local combat outcomes throughout. The [joint optimizer](spirejoy/g97_joint.py) uses clipped PPO, paired continuations for every legal choice at sampled branch points, relative action rankings and regularization. A second optimizer distills successful search-assisted fights into the combat policy with a full-action KL and a conditional play-action KL.

The [initialization audit](spirejoy/results/graph109-training.json) checks 47 tensors and the common starting policy. Only the terminal reward excludes the win signal during pretraining. The tactical search still evaluates local combat outcomes. The [online phase](spirejoy/g97_joint.py) samples all legal actions at selected fork roots. The three 152-batch arms share the same 128-batch parent, 24 additional joint batches and 96 archive steps per batch. Each batch also distills successful online fights for 48 steps.

| Arm | Starting weights | Training |
| --- | --- | --- |
| binary | Random | 128 batches with a win-only terminal return |
| practice | Same random weights | 64 batches with joy, then 64 with joy and winning |
| control | Practice | Joint updates and combat distillation |
| local | Practice | Same updates, plus softened search targets on 512 fork menus |
| full | Practice | Same as local with a replicated correction per legal action |

[Combat forks](spirejoy/g109_bank.py) span both heroes, the Act 1 boss and Act 2. Each of 2,693 legal decisions was simulated on three paired streams. Two streams set the targets. The third tests repeatability. A separate panel of 192 combat menus measures transfer. For each action, $p$ measures consecutive clears in the next three fights, including the current fight. Overall victory fills shorter windows. $q$ is their mean observed rule score. Each stream centers utility within its menu. Agreement in sign selects the smaller correction, capped at three logit units. Local uses zero correction.

$$
p_a=\frac{\mathbf1_{\rm clear1}+\mathbf1_{\rm clear2}+\mathbf1_{\rm clear3}}{3},
\qquad u_a=p_a\frac{1+q_a}{2},
\qquad d_{ia}=u_{ia}-\operatorname{mean}_{b\in A}u_{ib}
$$

$$
\delta_a=\operatorname{clip}\left(6\,\mathbf1_{d_{1a}d_{2a}>0}
\operatorname{sign}(d_{1a})\min(|d_{1a}|,|d_{2a}|),-3,3\right)
$$

$$
t=\operatorname{softmax}(z_{\rm search}/2+\delta),\qquad
L_{\rm fork}=-\mathbb E_s\sum_{a\in A} t_a\log\pi_{\rm net}(a\mid s)
$$

Each fourth archive step adds this [cross-entropy](spirejoy/g109_train.py) to the full-action and conditional play-action distillation losses. Each arm with the extra term samples 9,216 menus with replacement across updates. The student scores exclude search. No outcome or target is used for inference. [Action-level checks](spirejoy/results/graph109-signal.json) show higher probability for promoted actions at training menus. Expected three-fight clearance on held menus showed no reliable gain. [Reward disagreement](spirejoy/results/graph109-conflict.json) measures when the run-average score favors the action making less progress.

## Paired evaluation

Each row has 1,000 A10 starts per hero. A joyful win requires a full victory with run-average rule score at least 0.70. This threshold has no human validation. Exit size includes defeats. Capped attempts stay in the denominator. The same 1,000 openings recur across arms. The suffix _net disables combat search. Off and boost use the Full policy with zero and fourfold graph bias. Stock, extra and saving pair a cooler combat policy and higher potion search cost with control, local and full respectively.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 75 | 0 | 0 | 0.0% | 0.0% | — | 0.1879 | 16.8 | 0 |
| binary | Silent | 41 | 0 | 0 | 0.0% | 0.0% | — | 0.2111 | 18.1 | 0 |
| practice | Ironclad | 138 | 4 | 0 | 0.0% | 0.0% | — | 0.2246 | 18.9 | 0 |
| practice | Silent | 57 | 0 | 0 | 0.0% | 0.0% | — | 0.2756 | 19.8 | 0 |
| control | Ironclad | 197 | 3 | 0 | 0.0% | 0.0% | — | 0.2373 | 19.6 | 0 |
| control | Silent | 126 | 1 | 0 | 0.0% | 0.0% | — | 0.2878 | 20.6 | 0 |
| local | Ironclad | 206 | 10 | 0 | 0.0% | 0.0% | — | 0.2413 | 19.8 | 0 |
| local | Silent | 100 | 1 | 0 | 0.0% | 0.0% | — | 0.2845 | 20.3 | 0 |
| full | Ironclad | 192 | 6 | 0 | 0.0% | 0.0% | — | 0.2417 | 19.8 | 0 |
| full | Silent | 102 | 0 | 0 | 0.0% | 0.0% | — | 0.2882 | 20.4 | 0 |
| control_net | Ironclad | 25 | 0 | 0 | 0.0% | 0.0% | — | 0.1846 | 17 | 0 |
| control_net | Silent | 5 | 0 | 0 | 0.0% | 0.0% | — | 0.2244 | 18.4 | 0 |
| local_net | Ironclad | 20 | 0 | 0 | 0.0% | 0.0% | — | 0.1862 | 17.1 | 0 |
| local_net | Silent | 5 | 0 | 0 | 0.0% | 0.0% | — | 0.2281 | 18.3 | 0 |
| full_net | Ironclad | 22 | 0 | 0 | 0.0% | 0.0% | — | 0.1873 | 17.1 | 0 |
| full_net | Silent | 5 | 0 | 0 | 0.0% | 0.0% | — | 0.2292 | 18.3 | 0 |
| off | Ironclad | 190 | 2 | 0 | 0.0% | 0.0% | — | 0.2418 | 19.8 | 1 |
| off | Silent | 82 | 1 | 0 | 0.0% | 0.0% | — | 0.2854 | 20.3 | 0 |
| boost | Ironclad | 203 | 8 | 0 | 0.0% | 0.0% | — | 0.2378 | 19.9 | 0 |
| boost | Silent | 99 | 1 | 0 | 0.0% | 0.0% | — | 0.2843 | 20.4 | 0 |
| stock | Ironclad | 245 | 5 | 0 | 0.0% | 0.0% | — | 0.2471 | 20.2 | 0 |
| stock | Silent | 138 | 1 | 0 | 0.0% | 0.0% | — | 0.2926 | 20.9 | 0 |
| extra | Ironclad | 227 | 9 | 0 | 0.0% | 0.0% | — | 0.2454 | 20.2 | 0 |
| extra | Silent | 125 | 4 | 0 | 0.0% | 0.0% | — | 0.2904 | 20.6 | 0 |
| saving | Ironclad | 236 | 5 | 0 | 0.0% | 0.0% | — | 0.2494 | 20.3 | 0 |
| saving | Silent | 128 | 2 | 0 | 0.0% | 0.0% | — | 0.2905 | 20.7 | 0 |

The primary test is Full versus Local on Act 2. Entries below are differences in percentage points with paired 95% bootstrap intervals over openings. These intervals exclude training-run variation. Secondary contrasts are exploratory. [Separate temperature and potion comparisons](spirejoy/results/graph109-factor.json) use 4,000 additional simulations of the control on the same openings.

| Difference | Hero | Act 1 | Act 2 |
| --- | --- | --- | --- |
| practice-binary | Ironclad | +6.30 [+3.90, +8.90] | +0.40 [+0.10, +0.80] |
| practice-binary | Silent | +1.60 [-0.30, +3.30] | +0.00 [+0.00, +0.00] |
| local-control | Ironclad | +0.90 [-1.90, +3.80] | +0.70 [+0.10, +1.30] |
| local-control | Silent | -2.60 [-4.70, -0.20] | +0.00 [-0.30, +0.30] |
| full-local | Ironclad | -1.40 [-4.10, +1.20] | -0.40 [-1.20, +0.40] |
| full-local | Silent | +0.20 [-1.90, +2.30] | -0.10 [-0.30, +0.00] |
| full-control | Ironclad | -0.50 [-3.30, +2.40] | +0.30 [-0.30, +0.90] |
| full-control | Silent | -2.40 [-4.70, -0.10] | -0.10 [-0.30, +0.00] |
| full-off | Ironclad | +0.20 [-2.50, +2.90] | +0.40 [-0.10, +1.00] |
| full-off | Silent | +2.00 [+0.00, +4.00] | -0.10 [-0.30, +0.00] |
| boost-full | Ironclad | +1.10 [-1.10, +3.30] | +0.20 [-0.50, +0.90] |
| boost-full | Silent | -0.30 [-1.60, +1.00] | +0.10 [+0.00, +0.30] |
| full-full_net | Ironclad | +17.00 [+14.60, +19.60] | +0.60 [+0.20, +1.10] |
| full-full_net | Silent | +9.70 [+7.80, +11.60] | +0.00 [+0.00, +0.00] |
| saving-full | Ironclad | +4.40 [+1.30, +7.60] | -0.10 [-0.80, +0.60] |
| saving-full | Silent | +2.60 [+0.10, +5.20] | +0.20 [+0.00, +0.50] |

## Offer-conditioned choices

Percentages use picks divided by offers. Skipping uses all reward menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) is descriptive. Differences in survival and offer counts make rare cards especially noisy. [Full counts and follow-up](spirejoy/results/graph109-choices.json) · [First playable opportunity](spirejoy/results/graph109-case109.json)

| Card | Community | binary | practice | control | local | full | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 42.6% (87/204) | 55.5% (132/238) | 56.7% (143/252) | 62.4% (166/266) | 61.8% (154/249) | 46.4% (115/248) | 63.5% (153/241) |
| Juggling | 11.1% | 24.7% (58/235) | 19.4% (48/248) | 15.6% (41/262) | 18.5% (50/271) | 19.4% (53/273) | 17.7% (47/265) | 24.4% (67/275) |
| Stoke | 49.7% | 15.2% (5/33) | 22.7% (10/44) | 17.0% (8/47) | 21.7% (13/60) | 7.4% (4/54) | 24.5% (12/49) | 15.7% (8/51) |
| Thrash | 39.7% | 15.6% (5/32) | 18.9% (7/37) | 23.6% (13/55) | 15.6% (10/64) | 24.1% (13/54) | 44.0% (22/50) | 27.5% (14/51) |
| Ironclad skip | — | 24.5% (1588/6484) | 8.1% (602/7409) | 7.3% (580/7975) | 6.6% (536/8147) | 5.3% (426/8011) | 5.8% (459/7982) | 5.0% (397/8011) |
| Acrobatics | 45.0% | 36.5% (62/170) | 45.5% (95/209) | 44.0% (95/216) | 51.2% (111/217) | 52.2% (108/207) | 43.4% (92/212) | 53.4% (110/206) |
| Adrenaline | 76.0% | 12.5% (2/16) | 33.3% (8/24) | 56.7% (17/30) | 46.9% (15/32) | 48.4% (15/31) | 43.5% (10/23) | 37.0% (10/27) |
| Corrosive Wave | 13.0% | 27.3% (6/22) | 45.8% (11/24) | 55.2% (16/29) | 44.8% (13/29) | 64.7% (22/34) | 28.6% (8/28) | 64.7% (22/34) |
| Envenom | 28.1% | 25.0% (7/28) | 53.6% (15/28) | 33.3% (10/30) | 37.9% (11/29) | 43.3% (13/30) | 22.9% (8/35) | 50.0% (16/32) |
| Grand Finale | 3.7% | 20.8% (5/24) | 25.0% (5/20) | 12.9% (4/31) | 20.7% (6/29) | 29.0% (9/31) | 31.8% (7/22) | 25.9% (7/27) |
| Master Planner | 15.2% | 16.0% (4/25) | 17.4% (4/23) | 16.7% (6/36) | 22.2% (6/27) | 22.6% (7/31) | 6.5% (2/31) | 28.0% (7/25) |
| Prepared | 37.7% | 35.3% (165/468) | 61.0% (328/538) | 63.5% (375/591) | 59.9% (346/578) | 61.0% (356/584) | 52.5% (303/577) | 57.9% (341/589) |
| Silent skip | — | 23.8% (1334/5611) | 6.3% (391/6247) | 4.6% (313/6863) | 6.5% (433/6661) | 5.4% (366/6725) | 5.0% (332/6582) | 5.5% (372/6707) |

## Reproduction

Run from `spirejoy/` inside the prepared research workspace. The Git repository contains source and aggregates. Replication requires local simulator builds, feature tables, self-trained checkpoints, replay archives and diagnostic panels. The offline Apple Silicon package provides the frozen actors and a runner with instructions in START.md. It does not install a game mod. The public export step retains individual case records only under ignored runs.

~~~sh
mkdir -p runs/g109
uv run --locked python g109_dev.py 4
uv run --locked python g109_bank.py 6
uv run --locked python g109_conflict.py
for arm in local full
do
  uv run --locked --with torch python g109_train.py "$arm" 4
done
uv run --locked python g109_eval.py 4 binary practice control control_net stock
uv run --locked python g109_eval.py 4 local local_net extra full full_net off boost saving
uv run --locked --with torch python g109_proof.py
uv run --locked --with torch python g109_signal.py
uv run --locked --with torch python g109_audit.py 2
uv run --locked python g109_factor.py 4
for arm in control local full
do
  uv run --locked python g109_receipts.py "$arm" 3
done
for version in 108 109
do
  uv run --locked python g109_cases.py "$version" 3
done
uv run --locked python g109_public.py
uv run --locked --with torch python g109_report.py
uv run --locked python g109_repeat.py 4
uv run --locked python g109_release.py
~~~
