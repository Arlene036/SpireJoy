# Independent check of repeatability

The exploratory split of 128 openings per hero suggested a candidate filter. On 192 new parent starts per hero from 123630000, sample a draft menu with the same mechanism and play out each available action five times. Stream 0 reproduces the factual outcome on the original action. A rare action has probability below 0.01 under the parent. Compare two rules on the same starts.

1. The rare action has strictly highest terminal reward in stream 0.
2. The same rare action is strictly best in each of streams 0, 1 and 2.

Confirm against the original policy's top action using the mean terminal reward from streams 3 and 4. Use the same environment state and parent policy. Report retained menus, fraction with positive return difference, mean difference and menu bootstrap intervals. The primary endpoint is mean difference on retained menus, the secondary endpoint is the rate at which the chosen action remains the unique best one. A stricter rule selects a different population. Neither a high conditional rate nor a single lucky game is evidence that updating a policy with this filter would improve full-run results. No confirmation labels enter training.
