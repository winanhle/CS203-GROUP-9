# Intermediate CM4IR states predict part of the final reconstruction error

16 December 2026 · Matched four-evaluation experiment

**Yes.** On 64 held Oxford images at σ = .05, the four-state estimator reduced clean-LR prediction MSE by **1.76% [1.46%, 2.12%]** beyond a final-only ridge trained on the same AFHQ data. At the same LR edit drift, it reduced clean-LR MSE by an additional **1.46 [1.23, 1.70] ×10⁻⁶**, and the certified policy gained **0.00375 dB [0.00057, 0.00804]** on average. This incremental benefit is separate from the larger improvement over the previously archived ridge. The final reconstruction anchor was shared by every candidate.

## Implementation and test design

The sampler exposes its clean prediction immediately before each guidance step. The prototype projects four such predictions into LR during the existing model calls. In the positive-noise branch, prediction 4 is also the final anchor. Prediction 3 is immediately before the last guidance update. The extractor checks that stage 4 equals the native final measurement. On 16 spot-checks across operators and checkpoints, the full HR reconstruction matched the native CM4IR output bit-for-bit. All three estimators add zero neural function evaluations, and each restoration uses four calls. All 1,728 offered edits matched the nominal LR RMS drift to within 2.0×10⁻⁸. Verification record (`runs/trajectory_correction/verification.json`)

The target is the observed-space component of the clean final reconstruction error, (c_4=Ax_0-A\widehat x_4). If (q_t=S-A\widehat x_t), the final-only ridge uses (q_4) and the pre-final-only ridge uses (q_3). For the third estimator let (D=(q_2-q_1,q_3-q_2,q_4-q_3)). The fit first removes the affine component of (D) predictable from (q_4), then predicts residual error (c_4-\widehat c_4(q_4)) from the remaining innovations. This is a nested linear prediction test. The fitted innovations can alter the direction even after the base residual has been explained. Inference uses only the selection-view residuals and a blind scale stratum. Ground truth is used for offline fitting and measurement of outcomes. The same three DCT rings, ridge penalty, budget, achieved-drift matching and blind Gaussian gate apply to the matched estimators.

We ran 400 new reconstructions over 136 development identities, excluding the previous 48-image trajectory panel. Fit on 56 AFHQ identities. Test on 16 held AFHQ and 64 held Oxford identities, with two independent high-noise Oxford captures and the same sampler seed across the paired conditions. Train on bicubic with the Cat-256 L2 checkpoint. Test transfer to box averaging and the independent Cat-256 LPIPS checkpoint without refitting. The resulting 288 held reconstructions share the four-call protocol. Confidence intervals are image-paired 95% bootstrap intervals, averaging repeated observations within each image first. No reserved COCO pixels were accessed. Frozen experimental protocol (`TRAJECTORY_CORRECTION_PROTOCOL.md`)

## Primary results on Oxford at σ = .05

PSNR and LPIPS below are policy changes against the unedited anchor, including rejected candidates. Drift is the same .003125 LR RMS for every available ungated proposal. Clean-LR gain is positive for an error reduction.

| Estimator | Prediction MSE ×10⁶ | Ungated clean-LR gain ×10⁶ | Certificates / 128 | Policy ΔPSNR | Policy ΔLPIPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final-state ridge | 1243.98 | 10.35 | 27 | +0.01929 | +0.000147 |
| Pre-final-guidance ridge | 1290.02 | 9.83 | 33 | +0.02001 | +0.000108 |
| Four-state conditional innovations | **1222.06** | **11.81** | 31 | **+0.02304** | +0.000113 |
| Archived residual-only ridge | 1550.73 | 3.93 | 15 | +0.00883 | +0.000250 |
| Previous last-step temporal ridge | 1274.29 | 9.18 | 23 | +0.01780 | +0.000186 |
| Clean-target oracle | — | 49.80 | 49 | +0.06147 | −0.001284 |

Against the **new final-only ridge**, the trajectory improved clean-error cosine by **+0.02486 [0.02092, 0.02892]** and ungated PSNR by **+0.00431 dB [0.00332, 0.00548]**. The certified LPIPS difference was **−0.000035 [−0.000110, +0.000062]**. Against the **archived residual-only ridge**, the certified PSNR gain was **+0.01421 dB [0.00607, 0.02427]** and the certified LPIPS difference was **−0.000138 [−0.000438, +0.000175]**. The archived-ridge contrast includes the effect of refitting on the new AFHQ cohort and dividing by blind scale. The matched final-only contrast isolates access to the trajectory. Against the older temporal ridge, the new estimator improved prediction MSE by **4.10% [3.63%, 4.58%]**.

The predictive contrast passed on 61 of 64 Oxford identities and ungated clean-LR gain improved on 63. Certification remains sparse, including 85 trajectory edits that lowered actual clean-LR error but were rejected by the blind gate. After excluding the three largest image effects in a post-hoc sensitivity check, the mean ungated clean-LR advantage was **1.35 [1.14, 1.56] ×10⁻⁶**. The certified PSNR contrast then fell to **+0.00058 dB [−0.00034, +0.00141]**. The direction result is spread across the cohort. A few gate decisions account for much of the policy PSNR increment. Complete scores and paired contrasts (`runs/trajectory_correction/summary.json`)

## Which states matter and where the prototype fails

- **Stage 3 points toward a different target.** In the two outer rings, raw stage-3 cosine with its own clean error was **0.826 and 0.547**, then fell to **0.186 and 0.035** when evaluated against the final clean error. Pre-final-only ridge had **3.70% worse** final-error MSE than the matched final-state ridge at high noise and **41.58% worse** at low noise on Oxford. Its 33 certificates included one harmful edit in the high-noise primary panel.
- **The whole trajectory carries incremental directional signal.** In high-noise Oxford, **98.0%** of the fitted innovation's spectral energy was perpendicular to the final-only prediction. Compared with a freshly fitted same-protocol last-change-only probe, adding the earlier changes reduced prediction MSE in the two outer rings by **9.74 [5.91, 13.47]** and **10.50 [8.74, 12.43] ×10⁻⁶**. The lowest ring had no reliable improvement over using the last change. Earlier updates provide information especially on the finer parts of the edited band. Stage ablations and target-alignment tests (`runs/trajectory_correction/stage_attribution.json`)
- **The correction can disagree locally.** In `oxford_60` (`local image`), the trajectory gained **4.17 ×10⁻⁶** clean-LR MSE across the two captures. Gains were spread across much of the blue backdrop, with weaker or adverse contributions near parts of the cat's body. In `oxford_07` (`local image`), positive and negative changes around the fur and foreground almost cancelled, for **−0.02 ×10⁻⁶** relative to the final-only direction. Neither direction certified that image. The observed-LR gradient magnitude alone was a weak guide to benefit across the primary panel (Spearman 0.13). (local figure)
- **Better clean direction can lose the gate decision.** `oxford_51` (`local image`) gained **2.80 ×10⁻⁶** across two captures versus final-only. The trajectory gate rejected both, while final-only accepted one, so trajectory policy PSNR was **0.01894 dB lower** for this identity. On the disputed capture, the upper bound moved from −1.68 to +2.10 ×10⁻⁶ even though the true clean-LR gain increased from 11.19 to 13.12 ×10⁻⁶. Coverage measures evidential margin as well as clean alignment.

## Transfer and an edit-magnitude check

Each row compares the trajectory with the matched final-only ridge. No transfer row was used for fitting or choosing weights.

| Held condition | Images | Prediction MSE reduction | Added clean-LR gain ×10⁶ | Certified ΔPSNR |
| --- | ---: | ---: | ---: | ---: |
| AFHQ bicubic σ .025 | 16 | 1.52% [0.62%, 2.41%] | +0.18 [−0.18, 0.49] | +0.00383 |
| AFHQ bicubic σ .05 | 16 | 1.39% [0.96%, 1.78%] | +1.75 [1.30, 2.19] | 0.00000 |
| Oxford bicubic σ .025 | 64 | 2.18% [1.61%, 2.70%] | +0.38 [0.28, 0.49] | +0.00373 |
| Oxford box σ .05 | 24 | 1.75% [1.38%, 2.14%] | +1.51 [1.15, 1.87] | +0.00142 |
| Oxford LPIPS checkpoint σ .025 | 20 | 1.92% [1.18%, 2.66%] | +0.27 [0.11, 0.40] | +0.00078 |
| Oxford LPIPS checkpoint σ .05 | 20 | 1.36% [0.85%, 1.85%] | +1.04 [0.59, 1.49] | +0.00068 |

The gain transferred across the observed domains, operators and checkpoints as a prediction result. At low noise the archived ridge remained competitive. On AFHQ at σ .05, neither matched policy issued a certificate, despite better ungated directions. The tested domains are cats with synthetic Gaussian noise, so evidence for other classes or natural noise remains open.

As a follow-up, we allowed both estimates to choose their edit magnitude using the minimum of predicted quadratic LR risk along their own feasible direction, capped at .003125. The trajectory certified **33/128** and final-only **29/128**, versus 31 and 27 with fixed drift. The trajectory policy gained **+0.00395 dB [0.00073, 0.00830]** over the identically scheduled final-only policy. Mean offered edits achieved .00267 versus .00255, respectively. The added certified PSNR from this cap is small. This result belongs to a cap-matched follow-up, with the direction claim established by the equal-drift primary experiment. Magnitude comparison (`runs/trajectory_correction/restricted_step_summary.json`)

## Conclusion

Intermediate states add predictive information about final clean LR error after accounting for the final residual, and the benefit persists on new images and under operator and checkpoint changes. The useful feature is the residual's change over the trajectory. The pre-final residual by itself is a weaker predictor of the final target. The prototype clears the declared Oxford predictive and practical comparison, with a small policy gain and sparse high-noise certification. These are development results scoped to CM4IR, with the confirmation reserve kept closed. Prototype and exact replay (`TRAJECTORY_CORRECTION_REPRODUCE.md`)
