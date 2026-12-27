# SpireJoy · Scratch 67

One policy plays both Ironclad and Silent on A10. Every learned parameter starts from random initialization. The simulator, public input schema, static rule features, directed graph and short combat search are available from the start. The training objective excludes human choices, card preferences, remaining HP, deck length and skip bonuses.

The two-stage policy cleared the first boss in 87 of 1,000 Ironclad runs and 26 of 1,000 Silent runs. The joint-reward policy cleared it 107 and 46 times on the same openings. Both had zero full-run victories. Conditional highlight rates are undefined. The paired intervals for the difference in average rule scores include zero for both characters. Delaying victory credit did not show a benefit in this test.

The two main arms took 320 optimizer steps each. The W-only control took 126 because many batches contained no win variation. In each character, all W differences in training came from one distinct opening.

The controlled tower exchange located most of the first-boss improvement in the build export. A fixed combat example exposed a conflict between a delayed payoff and one-turn search. The research checkpoint is unsuitable for live recommendations.

[Full report in Chinese](spirejoy/GRAPH67.md) · [Training design](spirejoy/GRAPH67_PLAN.md) · [Trainer](spirejoy/g67_train.py) · [Independent rule model](spirejoy/joyrm/settled30.py) · [Results](spirejoy/results/graph67.json) · [Draft rates](spirejoy/results/graph67-picks.json) · [Graph controls](spirejoy/results/graph67-graph.json) · [Tower exchange](spirejoy/results/graph67-cross.json)

## Architecture

~~~text
POLICY     One bracket per input token. Counts depend on the visible state.

 Build   [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
         [take C+] [take D] [take E] [skip]
 Combat  [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice  [combat state ...] [discard Y] [discard Z]

      Per token   ID / kind / section / pooled IDs + numeric MLP
                  32 categorical slots + 210 numeric + 48 static
                  symlog → Linear(48) → SiLU → Linear(32)
                     [x0] [x1] [x2] … [xn]   width 32
                                  |
                       Shared Transformer block 1
                  /                                  \
        Build block 2B                       Combat block 2C
             RMSNorm                              RMSNorm
      option_i, global, kind_i             option_i, global, kind_i
        Build MLP → z_i                      Combat MLP → z_i
                 |                                    |
      + 1.2 gap_i + 0.8 supply_i         + clip((Q_i − max Q)/12, −9, 0)
         directed graph                     public combat search
                 |                                    |
          temperature 1                     temperature 1
       legal action softmax                   legal action softmax

 Each head    z_i = wᵀ SiLU(Wo option_i + Wg global + Wk kind_i + b) + c
 Each block   U = RMSNorm(X)                     2 heads × 16
              Q = U Wq, K = U Wk, V = U Wv
              Y = X + SelfAttention(Q, K, V)
              H = Y + SwiGLU(RMSNorm(Y))          32 → 80 → 32

TRAINING     One shared random initialization, no author checkpoint

 Step                1 … 64                       65 … 160
 full              J / 2         ── Adam ──→     (J + W) / 2
 joint             (J + W) / 2   ── Adam ──→     (J + W) / 2
 win               W             ── Adam ──→     W

 Combat event log → independent rule model → J       Run outcome → W
                         |                                |
                         +── select reward by phase ──────+
                                          |
                 Paired runs and full legal action sweeps
                    /                                \
       Build PPO, drafts only at forks          Combat PPO + fork loss
                    \                                /
              + Spread penalty on neural scores before fixed offsets
                                          |
                          Update shared layer and both towers
~~~

Each visible entity or legal option occupies a token. Its applicable categorical fields use embeddings and pooling. The numeric MLP receives 210 numeric slots and 48 static attributes. Attention is within the current observation. The two towers share the embedding and first self-attention block. Only the relevant second block and action head run on a decision. Fixed graph and search modifiers enter after the neural scores. The graph uses two of its ten fields for active coefficients. The v0.115.0 graph and v0.111.0 simulator have incomplete coverage across versions.

## Training objective

The terminal rule model averages combat scores over recorded encounters. B measures peak effective damage, C counts resource links with downstream impact, F measures productive additional draws and E counts repeated uses of supported instances. Each term is clipped to the unit interval. W marks an entire run won. Losses can earn J. The separate Pulse check scores final boss evidence only on wins.

$$
J=\operatorname{mean}_{b}(0.35B_b+0.30C_b+0.20F_b+0.15E_b)
$$

All arms have the same budget of 160 batches, each containing 16 pairs. The first 64 batches use 1,536 fresh rollouts and 512 continuations. The next 96 use 2,048 fresh rollouts and 1,024 continuations. Restored actions come from previous scratch simulations and receive no policy gradient. Their combat evidence still contributes to the run score. The main actor uses J/2 through batch 64 and (J+W)/2 afterward. Adam state carries across the boundary. The joint control receives both signals from the beginning. The win control receives only W. All use the same sampling temperature and matching probability recomputation.

PPO uses paired return differences except at swept decisions. Each sampled fork evaluates all legal options, with advantages centered on the old policy expectation. Draft updates use only swept menus. The objective weights draft, other build and combat rows by 0.30, 0.15 and 0.55. The combat auxiliary favors higher-return fork actions using a clipped log probability ratio centered by the menu's mean return. Training uses up to two Adam steps per batch at 0.00065, PPO clip 0.2 and a second-step KL cutoff of 0.012. Batches with no informative return differences make no update.

$$
L=L_{\rm PPO}+0.25L_{\rm combat}+0.01\left(0.30\,\mathbb{E}_{d}[(D-2)_+^2]+0.55\,\mathbb{E}_{c}[(D-4)_+^2]\right)
$$

D is the range of neural scores over legal choices before graph and search additions. The penalty applies to forked drafts and combat respectively. It treats every action symmetrically. The free arm omits it. The bare arm uses no graph during either training or evaluation. Off and boost vary only the graph at inference on full weights. Base is the full checkpoint after the first 64 batches.

## Independent floor-one evaluation

Four blocks of 250 fresh seeds per character, paired across settings. Results are from a single training seed. Intervals reflect variation across openings. A dash means the denominator is zero. J and Pulse are rule proxies for enjoyment. No blind human success rate is available.

| Character | Model | Act-1 | Act-2 | Wins | Pulse/wins | Pulse/runs | Mean-J | Skips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 30 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1742 | 20.4% (1147/5625) |
| Ironclad | base | 47 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1913 | 4.5% (281/6227) |
| Ironclad | joint | 107 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2163 | 7.5% (530/7114) |
| Ironclad | full | 87 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2179 | 6.2% (432/6948) |
| Ironclad | free | 144 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2448 | 0.2% (13/7601) |
| Ironclad | bare | 72 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2011 | 6.2% (409/6578) |
| Ironclad | off | 83 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2143 | 8.7% (589/6793) |
| Ironclad | boost | 107 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2192 | 4.3% (299/7008) |
| Silent | win | 10 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2004 | 22.8% (1156/5064) |
| Silent | base | 9 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2268 | 4.9% (263/5351) |
| Silent | joint | 46 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2596 | 8.5% (513/6071) |
| Silent | full | 26 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2647 | 7.7% (458/5933) |
| Silent | free | 66 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.3145 | 0.3% (19/6572) |
| Silent | bare | 22 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.239 | 6.9% (384/5559) |
| Silent | off | 28 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2613 | 9.0% (532/5895) |
| Silent | boost | 44 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.265 | 5.4% (319/5960) |

## Draft behavior

Picks per offer. The [community reference](spirejoy/results/graph15.json) is descriptive. The run populations differ in progression and encounter history.

| Card | Community | win | joint | full | free | bare | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% (1571/14151) | 25.5% (39/153) | 16.4% (34/207) | 14.4% (29/202) | 2.6% (6/234) | 7.3% (13/178) | 11.3% (22/194) | 19.4% (40/206) |
| THRASH | 39.7% (2213/5572) | 18.8% (3/16) | 35.0% (14/40) | 41.9% (13/31) | 69.0% (29/42) | 29.4% (10/34) | 31.2% (10/32) | 36.1% (13/36) |
| BLOODLETTING | 57.3% (7557/13184) | 32.6% (58/178) | 41.8% (92/220) | 56.4% (110/195) | 78.9% (183/232) | 37.9% (69/182) | 43.1% (84/195) | 66.8% (131/196) |
| STOKE | 49.7% (2782/5602) | 25.0% (4/16) | 34.2% (13/38) | 29.4% (10/34) | 76.2% (32/42) | 39.4% (13/33) | 48.3% (14/29) | 23.5% (8/34) |
| MASTER_PLANNER | 15.2% (736/4847) | 46.7% (7/15) | 15.8% (3/19) | 4.8% (1/21) | 4.0% (1/25) | 15.0% (3/20) | 16.7% (3/18) | 16.7% (3/18) |
| CORROSIVE_WAVE | 13.0% (617/4748) | 20.0% (2/10) | 40.9% (9/22) | 23.5% (4/17) | 9.5% (2/21) | 37.5% (6/16) | 6.7% (1/15) | 60.9% (14/23) |
| GRAND_FINALE | 3.7% (183/4907) | 33.3% (6/18) | 54.2% (13/24) | 31.2% (5/16) | 13.6% (3/22) | 55.0% (11/20) | 47.1% (8/17) | 31.6% (6/19) |
| PREPARED | 37.7% (12205/32390) | 28.8% (135/469) | 20.4% (115/564) | 48.7% (270/554) | 69.2% (417/603) | 35.6% (182/511) | 40.5% (223/550) | 54.8% (304/555) |
| ACROBATICS | 45.0% (4977/11060) | 30.4% (48/158) | 32.1% (61/190) | 35.4% (63/178) | 13.0% (26/200) | 31.1% (51/164) | 28.3% (51/180) | 46.6% (82/176) |
| ADRENALINE | 76.0% (3707/4877) | 38.5% (5/13) | 72.2% (13/18) | 50.0% (9/18) | 78.6% (22/28) | 42.9% (6/14) | 52.6% (10/19) | 50.0% (10/20) |
| ENVENOM | 28.1% (1372/4886) | 60.0% (6/10) | 22.7% (5/22) | 33.3% (7/21) | 0.0% (0/23) | 21.4% (3/14) | 19.0% (4/21) | 44.4% (12/27) |

## Reproduction

Run inside [spirejoy](spirejoy/) in the locked simulator environment on a fresh output tree. The [mechanics import guide](docs/bring-your-own-game.md) describes the optional game installation. The runner patches use the local research build at `runs/g39/fast/build`. No author policy weights are required. The first block prepares shared self-play states, held evaluation panels and the diagnostic replay. Reuse existing verified banks if available.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py wide 3
for arm in victory strict; do
  uv run --locked --with torch python g57_train.py "$arm" 3
done
for arm in victory strict; do
  uv run --locked --with torch python g59_train.py "$arm" 2
done
uv run --locked python g60_mix.py
uv run --locked --with torch python g60_train.py victory 2
uv run --locked --with torch python g61_train.py victory 2
uv run --locked --with torch python g61_strict.py 4
uv run --locked python g62_mix.py
uv run --locked python g62_bank.py 9
uv run --locked python g62_expand.py 8
uv run --locked python g62_front.py 8
uv run --locked python g62_widen.py 9
uv run --locked python g62_play.py
uv run --locked python g62_panel.py hold 3
uv run --locked python g63_mix.py
uv run --locked python g63_bank.py 8
uv run --locked python g63_front.py 8
uv run --locked --with torch python g63_train.py wide 3
uv run --locked python g64_mix.py
uv run --locked --with torch python g62_train.py full 2
uv run --locked python g62_run.py 4 full
~~~

The auxiliary panel and the archival exchange use frozen scratch policies. These are evaluation dependencies only. No tensor from the panel, exchange, game advisor or previous research runs initializes any actor.

~~~sh
uv run --locked --with torch python g65_train.py full 3
uv run --locked python g65_play.py
uv run --locked --with torch python g66_train.py full 3
uv run --locked python g66_run.py 4 base full

for arm in full joint win free bare; do
  uv run --locked --with torch python g67_train.py "$arm" 2
done
uv run --locked python g67_run.py 4 base full joint win free bare off boost
uv run --locked python g67_swap.py 3 66
uv run --locked python g67_swap.py 3 67
uv run --locked python g67_stage.py 3
uv run --locked python g67_review.py 3 full joint win bare free off boost
uv run --locked python g67_review.py merge
uv run --locked python g67_panel.py 3
uv run --locked python g67_followup.py
uv run --locked python g67_wins.py
uv run --locked python g67_picks.py
uv run --locked --with torch python g67_audit.py
uv run --locked --with torch python g67_graph.py
uv run --locked --with torch python g67_delta.py
uv run --locked --with torch python g67_report.py
uv run --locked python g67_release.py
~~~

The local Apple Silicon archive `runs/g67/Scratch67.zip` contains the CPU runner and frozen inference weights. The release check extracts it and reproduces the first opening for both characters under every setting. GitHub carries the code, aggregate results and reproduction instructions. The live advisor is unchanged.
