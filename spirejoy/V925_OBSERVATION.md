# Earlier-fight evidence audit

This is a read-only test for missing events. The joint reward currently scores two final encounters. An interaction can happen in the middle of a run and never appear in either recorded encounter. This audit measures coverage before changing any training window.

Use a separate target directory. The actor used to collect the existing batches and the one used for model evaluation must remain intact.

```bash
cd spirejoy
cargo +1.99.1 build --release --locked --example v9 --target-dir runs/v925/build
uv run --locked --with torch python -u v925_history.py eval
uv run --locked --with torch python -u v925_history.py pilot
```

* The evaluation command replays both complete 48-start panels for each character with frozen V9.22 weights and deterministic actions. These records are excluded from training and model selection.
* The pilot replays the first two prescheduled training starts of A for each character using the original sampling policy. It keeps all legal options, four repeats per option and the original exploration streams. It rejects any difference in the two saved binary training streams.
* Both modes reject changes to the earlier archive's contents, including reward choices, terminal state, decision counts and the two final encounters. An additional field stores observed earlier encounters with act, floor and the first decision offset. These data never enter the model input.
* The audit counts interactions in winning trajectories only. In each continuation it excludes events earlier than the first branch decision offset. Natural parents and branches have separate counters. Incomplete events are reported as unknown and contribute no positive observations. A repeated prefix shared across continuations does not establish independent evidence.
* The actor writes only observed combats with at least one decision. A status flash still lacks a unique source identifier. A verified row describes an observed interaction consistent with the scoring rule, with no estimate of its causal damage.

Each panel has its own advisory lock and an immutable schedule. To resume after interruption, run the same command. Intermediate archives and checkpoints stay local. The public outputs are aggregate counts only.

## Coverage

The [natural panel](results/v925-eval.json) completed all 192 replays. The [training pilot](results/v925-pilot.json) verified four parents and 208 continuations, including losses. Its paired binary inputs matched. Every observed encounter in the winning subset passed the event checks. The earlier column excludes 1,306 Ironclad and 1,295 Silent encounters shared with the parents. Both interaction columns show fights with evidence divided by fights observed in wins.

| Cohort | Character | Wins / starts | Earlier | Final two |
|---|---|---:|---:|---:|
| Natural evaluation | Ironclad | 82/96 | 96/1,811 | 43/164 |
| Natural evaluation | Silent | 66/96 | 427/1,426 | 87/132 |
| Training continuations | Ironclad | 100/104 | 74/1,047 | 61/200 |
| Training continuations | Silent | 101/104 | 135/899 | 65/202 |

The pilot found 209 earlier encounters with evidence. Earlier Silent encounters had 331 generation-linked events, 49 energy-linked events and 3 draw-linked events. No opposing-status event with verified resource use was observed in this pilot. Each character has only two training parents. Repeats and encounters on the same path are correlated. Expanding the scoring window alone could amplify channels that already dominate. No reward, action or checkpoint selection changed in this audit.

Only the separate frozen evaluation contained an earlier opposing-status event meeting the full resource criterion. A second encounter showed three consecutive status flashes after a draw action with three cards. Two drawn cards were played, but neither could be linked to a qualifying settled outcome. The existing rule excludes that sequence even if the window is expanded. These traces establish co-activation only. The full two-stage observation took 43 minutes and 9 seconds.
