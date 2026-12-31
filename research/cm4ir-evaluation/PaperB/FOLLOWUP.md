# Does minimizing the fourth input error favor too much feedback?

This separate development test follows an exploratory reanalysis of four previously scored CM4IR panels. It was written after the first impulse study began. It does not change that study or use a new holdout. The new retention branches use the same scored development identities, high and low noise, repeated draws, models and selected CM4IR schedules. The prior results comprise 330 captures, including repeats and overlapping Oxford images.

## Predictions

For each CM4IR prefix, select from retention r in {0, .25, .50, .75, 1} by minimizing pre-network MSE and again by minimizing final MSE. Use raw unrounded scores, with smaller r winning an exact tie. Let G = r_input − r_output. The previous direction predicts G ≥ 0. A single strict reversal refutes the universal ordering on that panel. Also report reversals costing at least 0.01 dB in decoded PSNR to distinguish near-ties. The weaker tendency requires a mean G of at least 0.10 and a positive lower paired 95% bootstrap bound. Report per-operator, both noise levels and all failures.

The main transfer question concerns SR with other domains, weights and schedules. As a stress test only, apply the same mathematical row-space definition to the full-rank blur. It acts on all feedback there, including weak modes. Do not claim that it isolates a comparable frequency band. The blur stress cannot confirm an SR-only hypothesis. The analysis uses clean information twice and is not deployable.

## Execution

Project the exact inherited component from call 3 onto the measured subspace with an orthonormal basis, leaving the remaining feedback, data step and fresh noise fixed. For blur P is the identity. Check r = 1 against the impulse study anchor within 0.001 dB and save the whole risk curve on both sides of prediction 4. Also record the effect of r = 0 versus 1 on measured and total risk. Share the first three calls and the native fourth call, then make four additional last calls. Retain PSNR, SSIM, LPIPS and clean RMSE for each r.

Report the 21 paired captures per operator as counts. Average repeats within image and noise, then average the two noise levels equally within image before summarizing G, PSNR regret and the fraction with a violation. Use 20,000 paired percentile resamples stratified by domain, seed 29122026. Thresholds are development heuristics and all intervals descriptive. These scores cannot be used as a new independent confirmation.

