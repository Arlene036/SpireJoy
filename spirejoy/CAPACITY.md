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
