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
