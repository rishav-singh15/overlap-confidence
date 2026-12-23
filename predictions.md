# Predictions, written before the results

Written on 22 December 2026, after the regression-only pilot and before any calibration,
test or stress fit was run. `results/run_log.csv` records a fingerprint of this file at the
start of every batch, so a later edit would show.

"Error" means the share of headline moves whose true gain is zero or less. "Gap" means actual
error minus claimed error. Every check uses the test or stress batches, never the calibration
batch.

| # | Prediction | Counts as right if |
|---|---|---|
| 1 | The regression's gap grows with overlap. | At 90% confidence, its gap is larger at every step from overlap 0 to 0.5 to 0.8 to 0.95. |
| 2 | The Bayesian model has a smaller gap, but acts less. | At 90% confidence and overlap 0.8, both its gap and its action rate are below the regression's. |
| 3 | Tuned thresholds keep the actual error near 10% on fresh companies. | For every model and overlap level that moves at least 30 times, the 95% interval of the actual error reaches down to 10% or lower. |
| 4 | Hidden demand breaks both models, even with tuned thresholds. | With tuned thresholds under hidden demand, the whole 95% interval of the actual error is above 10% for both models. |
| 5 | A confident wrong prior breaks the Bayesian model. | With the tuned threshold and the house-view prior, the whole 95% interval of its actual error is above 10%. |

If a setting has fewer than 30 moves, its prediction is marked "too few to judge" and not
right or wrong.
