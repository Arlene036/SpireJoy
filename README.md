# SpireJoy · Scratch 43

An A10 research policy for Ironclad and Silent learns from simulator runs. It shares one Transformer block and separates build decisions from combat execution. An independent rule model scores the complete run. The default checkpoint is `strict43`.

**Result.** No policy completed a run. Joyful wins per victory remain undefined. In 2,000 paired starts, the assisted policy `practice43` cleared Act I 74 times. Adding a loss on consistent draft preferences reduced that count to 15. The policy can respond to the graph and still miss opportunities to use what it drafts. We keep ranking experimental. The live advisor is unchanged.

[Full report and community pick rates](spirejoy/GRAPH43.md) · [Protocol](spirejoy/GRAPH43_PLAN.md) · [Paired outcomes](spirejoy/results/graph43.json) · [Independent replays](spirejoy/results/graph43-recheck.json) · [Combat choices](spirejoy/results/graph43-choices.json)

## Architecture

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

 TRAINING ONLY
   Independent rule model     combat events -> [burst] [links] [draw] [reuse] -> J
   Stage 1                    0.5 J
   Stage 2                    0.5 (J + full victory)
   Paired PPO                 main trajectories + mean over 4 new continuations
   Ranking ablation           same menu, unanimous pairs -> pairwise loss x 0.06
   Assisted arms only         progress + combat and later-act practice
~~~

The same actor handles both heroes. Each decision uses a shared block and one specialized block. Each token combines categorical embeddings, section, numeric state and static features. The [initialization check](spirejoy/g42_fixed.py) reconstructs the 209,810 trainable parameters from seed 401729 and verifies every starting tensor. No policy, critic or teacher weights come from a pretrained agent. No player actions, ratings or video frames are used for training.

The [graph](spirejoy/knowledge/README.md) adds a fixed residual of $1.2e_1 + 0.8e_5$ at reward menus using existing cards, acquisition order and candidates. Unknown mappings default to zero. The graph uses 0.115.0 data with a 0.111.0 simulator, so coverage is incomplete. This explicit prior can affect the randomly initialized policy as well. There is no reward for individual cards, graph agreement, skipping, deck size or remaining HP.

## Training

The [terminal scorer](spirejoy/joyrm/settled30.py) averages over all fights, including the last fight of a failed run. $B$ measures burst, $C$ linked outcomes, $F$ productive extra draws and $E$ reuse. $W$ is one only for a full clear. $J$ is a proxy for enjoyment. It has no human calibration.

$$
J=\operatorname{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),\qquad R_1=0.5J,\qquad R_2=0.5(J+W).
$$

* **Pretraining** uses 2,048 runs with the win bit removed from both trajectories and action forks. The standalone win-only control starts from identical random tensors and receives no informative advantage in 6,144 games.
* **Strict fine-tuning** restores the self-trained policy and Adam state and optimizes $R_2$ for 2,048 runs. All observed values of $W$ were zero, so the added term provided no learning signal. The assisted comparison instead continues a checkpoint with 5,632 extra self-play runs after pretraining. It includes bounded progress, combat forks, hard fights, first bosses and Act II continuations. Each pair receives the same starting weights, optimizer, opening schedule, temperature and number of main trajectories.
* **The [paired PPO update](spirejoy/g43_train.py)** uses four openings per hero in each of 128 batches, with two trajectories per opening. Up to one reward menu per hero and opening receives a [complete sweep](spirejoy/g43_play.py). We check the factual replay, exclude its stream and average four fresh policy streams for every legal option. The observed legal menu sets can diverge after the models change. Both arms use this mean in PPO. There is no critic.

The [ranking ablation](spirejoy/g43_rank.py) keeps ordered pairs $(i,j)$ only when $i$ beats $j$ on all four streams. Its optional loss gives menus equal weight and pairs equal weight within each menu. The coefficient is 0 for controls and 0.06 for ranking. A batch without eligible pairs contributes no ranking term.

$$
L=L_{\mathrm{clipped\ PPO}}+L_{\mathrm{practice}}+
\lambda\,\mathbb E_m\,\mathbb E_{(i,j)\in P_m}\log(1+\exp(z_j-z_i)).
$$

## Evaluation

Each actor plays 1,000 unseen openings per hero from the beginning at temperature 1, without retries or search. The two heroes have equal weight. The win-only continuation `victory43` retained the exact weights of `parent43`. Its measurements are paired duplicates. The experiment uses one initialization.

| Checkpoint | Wins | Act-I-clears | Act-II-clears | Mean-floor | Mean-J | Skips |
| --- | --- | --- | --- | --- | --- | --- |
| random43 | 0.0% (0/2000) | 0 | 0 | 1.7945 | 0.0838 | 25.5% (377/1479) |
| joy43 | 0.0% (0/2000) | 0 | 0 | 5.8715 | 0.1410 | 14.0% (949/6784) |
| strict43 | 0.0% (0/2000) | 0 | 0 | 6.7255 | 0.1681 | 2.2% (160/7248) |
| rank43 | 0.0% (0/2000) | 1 | 0 | 6.3160 | 0.1589 | 12.9% (927/7197) |
| parent43 | 0.0% (0/2000) | 63 | 1 | 9.6940 | 0.1935 | 0.0% (1/10426) |
| victory43 | 0.0% (0/2000) | 63 | 1 | 9.6940 | 0.1935 | 0.0% (1/10426) |
| practice43 | 0.0% (0/2000) | 74 | 0 | 10.1460 | 0.1985 | 0.5% (48/10508) |
| combine43 | 0.0% (0/2000) | 15 | 0 | 7.7130 | 0.1746 | 13.7% (1205/8767) |

### What changed

* [Fixed menus](spirejoy/results/graph43-fixed.json) show more probability on rare actions, including alternatives that consistently lost in paired simulations. Against an entropy-matched control, none of the four expected-return intervals excluded zero.
* [Module swaps](spirejoy/results/graph43-check-practice.json) isolate effects by routing one kind of decision through a different checkpoint. On 800 starts per hero, replacing only [map decisions](spirejoy/results/graph43-routes-practice.json) reduced mean floor by 1.35 for Ironclad and 1.46 for Silent. Replacing only draft decisions cost 0.54 and 0.63 floors.
* A [replayed discard](spirejoy/results/graph43-cases.json) gave a marked card 0.086% probability. Choosing it triggered an automatic defense and left room for an extra attack. The four legal choices reached the same final floor. The [broader diagnostic](spirejoy/g43_choices.py) covers 4,000 Silent games. It isolates the candidate flag in an auxiliary forward pass without changing the sampled action.

## Reproduction

Run from `spirejoy/` with the existing local simulator builds, matching static data, self-play banks and the fixed panel. Game assets, binary builds, raw trajectories and model weights are excluded from Git. The commands assume those inputs are present and the output directories are empty. Each new arm can also resume from a verified snapshot with `--resume`.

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
uv run --locked --with torch python g43_fixed.py
uv run --locked python g43_recheck.py 3
uv run --locked python g43_swaps.py 4
for experiment in strict practice; do
  uv run --locked python g43_holdout.py "$experiment" 5
done
uv run --locked python g43_routes.py 5 strict practice
uv run --locked python g43_cases.py
uv run --locked python g43_choices.py 7
uv run --locked python g43_release.py
~~~

The local Apple Silicon kit contains the eight checkpoint exports, weight tensors, CPU runner and offline scorer. See `START.md` after extraction. For the discard case, run `uv run --no-project python play.py Silent 133701189 --model combine43 --trace case.json` in the extracted directory. Use `--model strict43` for the strict experiment or `--model practice43` for assisted training. Use `--no-graph` for the inference ablation.
