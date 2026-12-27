# SpireJoy · Scratch 65

SpireJoy trains a shared Ironclad and Silent policy from random weights. A directed knowledge graph adjusts draft scores. A separate rule model evaluates combat outcomes at the end of each run. All decisions for training come from simulator self-play. No pretrained champion is loaded.

The primary policy cleared Act 1 in 149 of 1,000 Ironclad openings and 52 of 1,000 Silent openings. The win-only control cleared 32 and 12. The primary policy cleared Act 2 in only five and one respectively. Neither policy finished a run. The fraction of wins with a rule highlight is undefined. No human rated these test runs. These are experimental weights for offline use.

**The policy never skipped in 13,698 draft menus.** Replaying all 64 pretraining batches reproduced the same tensors. A first-order decomposition attributes about 86% of the Ironclad decline in mean skip log odds and 83% of the Silent decline to the signed draft auxiliary term. A separate uniform exploration penalty restored skipping but cut first-boss clears by 12.3 and 3.6 percentage points against its matched control. Across 16 batches evaluated at the last pretraining checkpoint the median ratio of its gradient norm to the reward gradient norm was 8.49.

Turning the graph off at inference changed the top choice on 14 of 160 Ironclad menus and 4 of 160 Silent menus. Comparing two actors trained with and without the graph, both evaluated without it, changed 50 and 47 top choices. These differences include the effect of visiting different training states. Only one underlying training opening per hero produced any differences in full-run victory between paired trajectories or menu branches.

The primary actor never selected Master Planner in 23 offers, including 10 offers with at least three discard-related components in the deck. In those ten states the graph raised its mean probability from 2.5% to 4.2%. Across all 1,000 Silent openings, 50 runs showed discard-funded output, compared with 13 under the victory control. Survival changes the number of opportunities. These observations do not demonstrate reliable synergy planning.

[Study and card-level results](spirejoy/GRAPH65.md) · [Primary protocol](spirejoy/GRAPH65_PLAN.md) · [Exploration protocol](spirejoy/GRAPH65_EXTRA.md) · [Main data](spirejoy/results/graph65.json) · [Exploration results](spirejoy/results/graph65-extra.json) · [Gradient replay](spirejoy/results/graph65-credit.json) · [Graph tests](spirejoy/results/graph65-audit.json) · [Matched decisions](spirejoy/results/graph65-matched.json)

## A10 evaluation

Each condition uses the same 1,000 floor-one openings per hero. Percentages for rule highlights use wins as the denominator and a dash denotes an empty denominator. J is the mean terminal score over all runs. Skip counts use all recorded draft menus.

| Hero | Policy | Act1 | Act2 | Wins | Highlights/wins | J | Skips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 32 | 0 | 0 | — | 0.1699 | 20.9% (1161/5546) |
| Ironclad | base | 96 | 0 | 0 | — | 0.2204 | 0.0% (2/7003) |
| Ironclad | mixed | 146 | 4 | 0 | — | 0.2518 | 0.0% (0/7677) |
| Ironclad | full | 149 | 5 | 0 | — | 0.2551 | 0.0% (0/7476) |
| Ironclad | bare | 163 | 2 | 0 | — | 0.236 | 0.0% (1/7765) |
| Ironclad | off | 148 | 5 | 0 | — | 0.2542 | 0.0% (0/7502) |
| Ironclad | boost | 161 | 5 | 0 | — | 0.2569 | 0.0% (0/7603) |
| Silent | win | 12 | 0 | 0 | — | 0.1979 | 22.3% (1127/5060) |
| Silent | base | 24 | 0 | 0 | — | 0.2607 | 0.0% (0/5673) |
| Silent | mixed | 65 | 1 | 0 | — | 0.3229 | 0.0% (0/6549) |
| Silent | full | 52 | 1 | 0 | — | 0.3207 | 0.0% (0/6222) |
| Silent | bare | 74 | 0 | 0 | — | 0.3195 | 0.0% (0/6741) |
| Silent | off | 46 | 0 | 0 | — | 0.3188 | 0.0% (0/6168) |
| Silent | boost | 46 | 1 | 0 | — | 0.3198 | 0.0% (0/6172) |

**full** trains on individual draft choices only where every legal action was simulated. **mixed** also applies paired run returns to unswept draft decisions. **bare** removes the graph during both stages. **off** and **boost** use the full weights with graph strength zero and four respectively. **base** is the snapshot after joy-only pretraining. **win** uses victory as its only terminal signal.

### Matched short fine-tuning test

The two joy-pretrained arms restart Adam from the same weights. **resume** keeps the primary loss. **explore** adds 0.01 times the KL divergence from a uniform distribution over legal draft actions to the policy at swept draft decisions. **binary** starts at the win-only snapshot. All three run for 48 fine-tuning batches. Only compare the effect of the regularizer against resume.

| Hero | Policy | Act1 | Act2 | Wins | Highlights/wins | J | Skips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 26 | 0 | 0 | — | 0.1694 | 19.3% (1069/5528) |
| Ironclad | resume | 155 | 4 | 0 | — | 0.2355 | 0.0% (1/7528) |
| Ironclad | explore | 32 | 0 | 0 | — | 0.1721 | 23.2% (1307/5622) |
| Silent | binary | 9 | 0 | 0 | — | 0.1981 | 20.7% (1038/5012) |
| Silent | resume | 48 | 0 | 0 | — | 0.2873 | 0.0% (0/6082) |
| Silent | explore | 12 | 0 | 0 | — | 0.1996 | 23.6% (1213/5139) |

## Joint policy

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

TRAINING     Same neural initialization for both heroes and all arms

 Random weights → 64 batches of J / 2 → 96 batches of (J + W) / 2
                                          8 new pairs + 8 restart pairs
 Control        → 64 batches of W     → 96 batches of W

 Combat events → separate rule model → J      Victory → W
                                      |
             Sample 10 draft and 6 combat fork sites per batch
                       Try each available action
               /                                    \
   Draft PPO on swept menus only       Other build + combat PPO
   (mixed also uses unswept picks)     paired returns except at forks
               \                                    /
             + 0.25 × signed log-ratio loss on swept menus
                                      |
                 Update shared block and both towers

 SECONDARY   From batch 64, reset Adam and run 48 batches
             resume   same losses       explore   + 0.01 × KL(U || πdraft)
             binary   W only
 TEST        Floor-one starts, frozen Pulse assesses full victories
~~~

A single policy shares its embeddings and first attention block across heroes and towers. The input includes card identities and a 48-column static content table. The directed graph adjusts draft logits after the network. It has no trainable parameters. Combat uses a one-turn planner over three sampled hidden states with four continuations each. The policy samples legal actions at temperature one. Action probabilities are recomputed with the same offsets during training.

Each arm starts with the same random initialization. Pretraining uses 64 batches of 32 new trajectories. Fine-tuning uses 96 batches of 32, half from floor one and half from shared simulator self-play states. Restored actions receive no policy gradient. Training samples up to ten draft and six combat menus per batch. It runs one continuation per legal action at each sampled menu.

The separate [rule model](spirejoy/joyrm/settled30.py) reads the recorded fights after a run. Each fight scores effective burst (35%), productive resource links (30%), useful draws (20%) and supported reuse (15%). Their mean across fights gives J, including losses. W is one for a full victory. The two stages use J/2 and (J+W)/2. The win-only control uses W throughout. The policy objective combines clipped PPO with a signed log-ratio term over all actions at swept menus. No part of the reward uses named picks, graph agreement, deck size, HP or skipping. Player decisions and community pick rates stay out of training.

[Training](spirejoy/g65_train.py) · [PPO objective](spirejoy/g65_ppo.py) · [Exploration test](spirejoy/g65_regular.py) · [Reproduction checks](spirejoy/g65_release.py)

## Reproduction

Run inside `spirejoy/` in the locked simulator environment on a fresh output tree. The [mechanics import guide](docs/bring-your-own-game.md) describes the optional game installation. The runner patches use the local research build at `runs/g39/fast/build`. No author policy weights are required. The first block prepares shared self-play states, held evaluation panels and the diagnostic replay. Reuse existing verified banks if available.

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

The training arms use distinct output directories. The optional guide is tested on development openings only.

~~~sh
for arm in full mixed bare win; do
  uv run --locked --with torch python g65_train.py "$arm" 3
done
for arm in resume explore binary; do
  uv run --locked --with torch python g65_regular.py "$arm" 2
done
uv run --locked python g65_play.py
uv run --locked python g65_reset.py 2
uv run --locked python g65_guide.py
uv run --locked python g65_pilot.py 2
uv run --locked python g65_panel.py 3
for job in credit balance audit matched transfer validate; do
  uv run --locked --with torch python "g65_${job}.py"
done
uv run --locked python g65_run.py 4 base win mixed bare full off boost
uv run --locked python g65_extra.py 4 binary resume explore
uv run --locked --with torch python g65_extra.py report
uv run --locked python g65_review.py 3 win mixed bare full
uv run --locked python g65_review.py merge
for job in execution search followup wins picks report release; do
  uv run --locked python "g65_${job}.py"
done
~~~

The local Apple Silicon macOS archive `runs/g65/Scratch65.zip` includes a CPU runner, all ten policy settings and the results. Packaging checks the first opening of each hero for each actor after extraction. GitHub contains the source and aggregate data. The game advisor is unchanged.
