# How much does the attention architecture matter?

**Task.** Predict the frequency of eight combat events after a simulated card reward. Every network receives the same 656 features per token, including the same hand-engineered interaction features. The selected option indexes the prediction row. The benchmark tests event forecasting. It cannot measure win rate or establish that a policy will pick the component that unlocks a combo.

**Data.** All 2,713 observed reward choices from 128 simulation-only training runs. All predictors see the same state and action examples. Test data comprise 96 starts per character from the frozen collection policy, at indices 96–191 in a separate simulator seed list. The target looks up to three fights ahead, using the first six turns of each. No human input or community frequency is a target.

**Control.** Each neural network uses three initializations, eight epochs, identical shuffles within each initialization, batch size 64 and AdamW at 0.0007. A padding mask excludes nonexistent tokens. Each model predicts the eight events with binary cross-entropy. For each model, squared errors are averaged over decisions within a start, then over the three fits, events and starts. The role-specific afterstate reference uses regularized logistic regression on 63 hand-engineered features including the proposed addition and its resource densities. It has different inputs and a different loss implementation.

| Predictor | Trainable parameters | Ironclad MSE | Silent MSE | Silent discard prompt | Silent discard → auto-play match |
|---|---:|---:|---:|---:|---:|
| Role frequencies | — | .06985 | .06171 | .06807 | .04139 |
| Per-token MLP + mean pooling | 106,760 | .04078 | .04688 | .08672 | .03522 |
| Candidate cross-attention | 55,352 | **.03434** | .04162 | .08321 | .03295 |
| Two Transformer layers + candidate cross-attention | 111,992 | .03727 | .04348 | .08364 | .03684 |
| Proposed deck + logistic regression | 512 per character | .03958 | **.04094** | **.05760** | **.02469** |

Lower is better. The Transformer minus MLP mean error difference is −.00351 for Ironclad (95% paired interval −.00528 to −.00180) and −.00340 for Silent (−.00594 to −.00110). Intervals resample starts. They condition on the three trained networks and do not cover all training randomness.

The additional layers help over mean pooling on the aggregate task. The smaller cross-attention model has the lowest mean error of the neural networks on both characters. For Silent, the role-only constant beats every neural network on the discard prompt. The projected resource features do best on this event. A predictor can identify decks likely to trigger an event while being unable to rank a single extra card over skip. The early fork experiment separately evaluates changes within the same state.

[Training code](capacity.py) · [Frozen evaluation](capacity_eval.py) · [All eight outcomes](results/v5-capacity.json) · [Resource projection](v4_forecast.py) · [Within-state test](v4_contrast.py)

## Do these predictions change the first decision?

The diagnostic uses 64 early reward menus per character from training starts. Menu selection prioritizes infrequent combinations of eight mechanic flags across all cards, independent of the outcome. The simulator tried all 514 alternatives. Each branch uses the same frozen continuation after the first action. The continuation is the shallow control, including its future picks. The reported wins are conditional continuations, not new full-run estimates for V5.

| First decision | Ironclad changes / 64 | Wins | Highlight wins | Silent changes / 64 | Wins | Highlight wins |
|---|---:|---:|---:|---:|---:|---:|
| Instinct | 0 | 46 | 35 | 0 | 48 | 21 |
| V5 | 0 | 46 | 35 | 0 | 48 | 21 |
| V5 with half the Instinct contribution | 2 | 46 | 34 | 2 | 48 | 20 |
| V5 correction alone | 39 | 50 | 33 | 39 | 46 | 19 |
| Separate paired readout | 43 | 50 | 32 | 28 | 48 | 25 |

The paired readout fits a ridge regression on differences within a menu. It concatenates the frozen 48-dimensional candidate state with 63 projected deck features. Each start and all its branches stay in one of four folds. Only this readout is cross-fitted. The shared policies previously trained on the source starts. The fitted coefficients are restricted to the probe. They do not change the benchmark actor.

- At least two choices won in 103 of 128 menus. Every branch won in 54. Hindsight reveals at least one highlight win in 55 Ironclad and 41 Silent menus. This is an optimistic bound from one trial per arm.
- For Silent, the paired readout lowers within-menu MSE for observed discard-to-auto-play matches from .02542 under the no-difference prediction to .01764. Its return MSE only changes from .02562 to .02487. Ironclad return MSE worsens from .01731 to .01801.
- Five mechanically selected menus happened to contain Master Planner. The branch that took it won four times. There were 11 observed manual plays across four runs. None of the 14 subsequent discard-to-auto-play matches occurred later in the same fight as an observed manual play of that card. This timing check does not identify a causal source and can miss terminal events.

The return intervals include zero for the paired readout in both roles. The one-step results do not justify replacing the full policy or turning off its Instinct score.

[All alternative counts](results/v4-contrast.json) · [Within-state predictions and observed use](results/v5-fork-probe.json) · [Readout implementation](v5_fork_probe.py)
