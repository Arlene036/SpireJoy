# SpireJoy · Scratch 40

SpireJoy trains a dual-tower Transformer for Ironclad and Silent on A10. A separate deterministic rule model evaluates combat events after a run ends. A directed knowledge graph supplies a soft prior for draft options. The policy learns entirely from simulation.

**Research checkpoints.** The independent two-stage model has 0 full wins in 4,000 held-out games. The victory term changed 0 advantage entries in fine-tuning. The live advisor remains unchanged.

[Strict protocol](spirejoy/GRAPH40_FRESH.md) · [Continuation controls](spirejoy/GRAPH40_PLAN.md) · [Evaluation and draft distributions](spirejoy/GRAPH40.md) · [Restart results](spirejoy/results/graph40-restart.json) · [Continuation results](spirejoy/results/graph40.json)

## Model

~~~text
INPUT TOKENS   One bracket represents one entity or action
  Both     [hero, act, floor, HP, gold, A10] [boss] [map] [relic] [potion] ...
  Build    [deck A x2] [deck B+] [offer C+] [offer D] [offer E] [skip] ...
  Combat   [enemy] [power] [hand A] [pile] [play B on enemy] [end turn] ...

        ID, type, section + numeric MLP (incl. 48 static features)
                    [x0]  [x1]  [x2]  ...  [xn]       width 32
                                  |
              Shared Transformer block 1, 2 heads x 16
                U = RMSNorm(X)    Q,K,V = U Wq, U Wk, U Wv
                Y = X + SelfAttention(Q,K,V)
                H = Y + SwiGLU(RMSNorm(Y))    32 -> 80 -> 32
                                  |
                 +----------------+---------------+
                 |                                |
       Build Transformer 2B            Combat Transformer 2C
       attention, FFN, norm            attention, FFN, norm
                 |                                |
       [option, state, kind]            [option, state, kind]
           SiLU + linear                     SiLU + linear
                 |                                |
   graph -----> (+) draft only                    |
                 |                                |
           masked softmax                   masked softmax
                 |                                |
           P(build action)                 P(combat action)

 TRAINING ONLY    Recorded combat events -> independent rule model J
                  Complete victory bit W -> phase 2 only
                  Paired clipped PPO updates both towers and shared block
~~~

The [actor](spirejoy/g26_model.py) has 209,810 trainable parameters. The two branches share the input encoder and the first self-attention block. Each decision uses just one specialized block and policy head after the shared block. Input tokens include game identities, numerical fields, upgrade and count information and a fixed table of 48 content features. Self-attention derives Q, K and V from those tokens. The [graph](spirejoy/knowledge/README.md) uses the acquired deck and the current offers. Two of ten fields contribute a fixed logit offset, 1.2 times the unmet need plus 0.8 times reverse support. Unmapped cards have zero offset. Graph data cover game version 0.115.0, the simulator targets 0.111.0.

## Training

[Strict training](spirejoy/g40_fresh.py) initializes the policy from random state 401729. The only fixed inputs are game data, model schema and graph rules. No pretrained player, human decisions or human ratings enter optimization. [Initialization checks](spirejoy/results/graph40-random.json) reconstruct the state and compare exported policies.

The [rule model](spirejoy/joyrm/settled30.py) scores every observed fight including the last loss. It averages a weighted sum of peak effective damage (35%), productive resource transfers (30%), effective extra draws (20%) and instance reuse (15%). It does not reward individual cards, graph agreement, deck size, skipping or residual HP.

* Pretrain for 2,048 games on $0.5J$. Suppress every victory bit, including alternative continuations.
* Fine-tune for 4,096 games on $0.5(J+W)$, with full-game victory $W$. Keep optimizer state across stages.
* Train the control for 6,144 games on $W$ alone, using the identical starting tensors and openings.

[Clipped PPO](spirejoy/g27_train.py) uses differences between two paired rollouts in place of a critic. Sampled draft menus evaluate every legal action. The previous action probabilities weight centered branch returns. The PPO clip range is 0.8 to 1.2. Draft, other build and combat losses have weights 0.30, 0.15 and 0.55.

The [continuation study](spirejoy/g40_train.py) starts from a second self-trained checkpoint and compares 1,536 additional games per arm. `pre` is the common parent, `win` uses only full victories, and `course` uses a truncated final-loss score plus a fading progress term and combat practice. `flat` adds uniform draft cross entropy. `fork` derives its target from three paired continuations for every legal option. `late` adds PPO on resampled Act II decisions with frozen Act I prefixes. These interventions have separate training budgets from the strict experiment.

## Results

Each row uses the same 2,000 starts per hero. The first four rows show victory-only from scratch, the end of pretraining and the two fine-tuning snapshots. Act counts are cumulative clears. Mean J includes losses. It measures a rule proxy. Human enjoyment remains unevaluated.

| Policy | Full-wins | Act-I | Act-II | Floor | Mean-J | Skips |
| --- | --- | --- | --- | --- | --- | --- |
| random40 | 0.0% (0/4000) | 0 | 0 | 1.79 | 0.0829 | 23.9% (735/3073) |
| joy40 | 0.0% (0/4000) | 1 | 0 | 5.82 | 0.1399 | 13.1% (1809/13781) |
| mid40 | 0.0% (0/4000) | 2 | 0 | 5.86 | 0.1471 | 0.6% (80/13802) |
| two40 | 0.0% (0/4000) | 1 | 0 | 6.15 | 0.1686 | 0.2% (24/14034) |
| pre | 0.0% (0/4000) | 95 | 0 | 9.47 | 0.2452 | 0.005% (1/20609) |
| win | 0.0% (0/4000) | 95 | 0 | 9.47 | 0.2452 | 0.005% (1/20609) |
| course | 0.0% (0/4000) | 150 | 1 | 9.56 | 0.2483 | 0.3% (70/20949) |
| flat | 0.0% (0/4000) | 32 | 0 | 7.78 | 0.1709 | 22.8% (3932/17254) |
| fork | 0.0% (0/4000) | 31 | 0 | 7.92 | 0.1749 | 22.7% (4013/17642) |
| late | 0.0% (0/4000) | 26 | 0 | 7.69 | 0.1852 | 21.6% (3961/18372) |

The [fixed menu audit](spirejoy/results/graph40-transfer.json) separates changing the action distribution from choosing better actions. The [draft substitution](spirejoy/results/graph40-swap.json) holds other decision modules fixed. [Act II tests](spirejoy/results/graph40-exam.json) condition on a parent reaching the second act and stay separate from full-run metrics.

## Reproduction

Run the commands from `spirejoy/`. The matching simulator tree, game schema, content tables and graph mapping must be available locally. The private build tree starts under `runs/g14/fast/build`. Large simulation records, game inputs and checkpoints are local. Use new output directories for a new run. The strict experiment only needs the compiled samplers from g30 and g39 and the packaged source dependencies. It generates both models from random weights.

~~~sh
mkdir -p runs/g40
for arm in fresh victory; do
  uv run --locked --with torch python g40_fresh.py "$arm" 2
done
uv run --locked python g40_restart.py 4 random40 joy40 mid40 two40
uv run --locked --with torch python g40_restart.py report
uv run --locked python g40_cards.py restart 2
~~~

The optional continuation study checks the hashes of the self-play parent, cached training starts and simulator builds. It requires the existing local provenance files, including `runs/g39/boss/step128`. The new private runner switches from the frozen parent to the current policy at Act II. Evaluation starts fresh and never needs this switch.

~~~sh
uv run --locked python g40_build.py
uv run --locked python g40_bank.py 4
uv run --locked python g40_menus.py 4
uv run --locked --with torch python g40_random.py
for arm in win course flat fork late; do
  uv run --locked --with torch python g40_train.py "$arm" 3
done
uv run --locked python g40_eval.py 4 root pre
for arm in win course flat fork late; do
  uv run --locked python g40_compare.py "$arm" 4
done
for step in 64 96; do
  uv run --locked --with torch python g40_fixed.py "$step"
done
uv run --locked --with torch python g40_transfer.py
uv run --locked --with torch python g40_exam.py 4
uv run --locked python g40_swap.py 4
uv run --locked --with torch python g40_report.py
uv run --locked python g40_cards.py continuation 4
uv run --locked python g40_receipts.py 4
uv run --locked python g40_release.py
~~~

The local experiment kit contains the policy weights, graph offsets, CPU simulator, rule scorer, results and a command-line player. From the extracted kit on Apple Silicon, run `python3 play.py Silent 130303000 --model two40`. Use `--no-graph` for an inference-only intervention. The simulator samples with temperature 1 by default. The live advisor remains unchanged.
