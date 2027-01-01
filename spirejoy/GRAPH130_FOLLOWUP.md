# Diagnostic after the initial fit

Can an apparently good draft action depend on the policy that plays the rest of the run? This exploratory check uses the old held-out bank. It cannot confirm a result on unseen menus.

Use ten completed draft menus per hero and assigned reward ordinal (1, 3, 5, 7), sampled with a fixed RNG without looking at card identities, preferences, logged action values or run outcomes. Every option including skip gets four new streams, each with parent and dense from the next decision to termination. Force only the recorded prefix and this action. Validate snapshots, prior battle records and legal options. Discard a whole menu if any arm hits a cap. Do not feed these trials to the policy.

Estimate the effect of updating the continuation on all actions and compare policies on the *same* menus. Select the action on two streams and measure it on the other two, then reverse. Report how often the apparent best option changes and how often it changes between streams even when the policy does not. Estimate whether selecting with the same policy helps after subtracting the other-policy selector's performance, evaluated on common held-out streams. Split ties uniformly. Include per-menu paired uncertainty. This is a test of the continuation mismatch, not a controlled test of long-term planning or evidence of human satisfaction.
