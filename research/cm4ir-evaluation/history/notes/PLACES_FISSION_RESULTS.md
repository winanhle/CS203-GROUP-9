# COCO refusal audit and locked Places365 directional validation

## Why the ordered envelope rejected useful corrections

All **112 refused CM4IR proposals** on the earlier low-noise COCO run improved clean LR MSE and PSNR. LPIPS improved on 69. The table below decomposes the ordered upper bound on those proposals. Units are 10⁻⁶ clean LR MSE.

| Component | Median | Middle 50% |
|---|---:|---:|
| Point estimate from noisy LR | −34.234 | [−36.424, −31.489] |
| Low-band uncertainty allowance | +37.457 | [+36.205, +38.201] |
| Out-of-band uncertainty allowance | +0.286 | [+0.001, +2.296] |
| Ordered upper bound | +4.464 | [+2.454, +6.656] |
| True clean LR change | −17.984 | [−20.943, −13.759] |

Removing the full tail allowance would only rescue 11 of the 112 and would invalidate the old proof. The middle refused candidate needed its low-band allowance reduced by 12.1% with the other terms held fixed. A learned ellipsoid screened in five folds on the old COCO data rescued none of the refusals in the tested regularization variants. It lost four or five earlier approvals when its coverage was combined with an ordered bound in a split error budget. The useful target was the penalty for validating arbitrary directions from the same observation.

## Narrower valid bound for one independent direction

Let y be the original Gaussian observation and u independent Gaussian noise with the same known covariance. Use y_s = y + τu to construct exactly one 4-NFE anchor and one lifted BlockJS candidate. Use y_v = y − u/τ to evaluate it. The two noise views are jointly Gaussian with zero cross-covariance. Conditional on the selection view and sampler randomization, the actual candidate direction is fixed. Its one-sided 95% loss upper bound comes from a scalar Gaussian contrast. There are no extra neural calls when evaluating that contrast and no selection among candidates using the validation view.

At τ=0.25 the selection view has 3.08% larger noise SD. At the locked LR drift the validation uncertainty adds 9.56×10⁻⁶ MSE to the bound. The proof assumes white Gaussian noise and the correct noise scale. In a 30,000-draw perfect-anchor stress test, the independent direction falsely passed 595 times (exact model probability for that synthetic experiment 1.946%). Direction selection from the validation view falsely passed every trial. With actual noise SD 10% above the assumed value, 6,237 trials falsely passed. The statistical target remains harm probability under the specified noise law, not perceptual quality or safety conditional on acceptance.

The exploratory COCO pilot matched the two split-view gates on the same realized proposal. Validation accepted 30/32 for CM4IR, versus 5/32 for ordered on that split candidate. The split proposal was recomputed using the perturbed input. Within the 24 images drawn from the old refusal set, 22 were now accepted. The full pilot ΔPSNR was −0.00477 dB and ΔLPIPS +0.000158 against unsplit ungated BlockJS. The pilot never included any Places365 image.

## Locked Places365 results

All 100 Bedroom-class images in Places365-Standard validation were evaluated with the same official Bedroom checkpoint as COCO. The box operator, nominal Gaussian σ of 0.025 and offered LR RMS drift of 0.003125 were held fixed. Both restorers used four neural evaluations per pipeline. The largest absolute drift mismatch among available proposals was 8.85×10⁻¹⁰. Abstentions preserve the anchor, so mean realized drift on CM4IR was 0.002625 for the validator and 0.003125 for the ungated controls.

| Restorer | Unsplit ordered | Split ordered | Split validator | Observed clean LR harms from validator |
|---|---:|---:|---:|---:|
| CM4IR | 19/100 | 14/100 | 84/100 | 0 |
| PnP-CM | 100/100 | 100/100 | 100/100 | 0 |

CM4IR gained 70 percentage points over the ordered gate applied to the identical split proposal (paired 97.5% CI [59, 80]) and 65 points over unsplit ordered (CI [54, 75]). Positive PSNR and negative LPIPS changes favor the split validator.

| CM4IR comparator | ΔPSNR, dB [97.5% CI] | ΔVGG-LPIPS [97.5% CI] |
|---|---:|---:|
| Split ordered | +0.01960 [+0.01548, +0.02407] | −0.000419 [−0.000620, −0.000206] |
| Unsplit ordered | +0.01546 [+0.01082, +0.02005] | −0.000447 [−0.000816, −0.000082] |
| Split ungated BlockJS | −0.00608 [−0.00999, −0.00285] | +0.000004 [−0.000168, +0.000182] |
| Unsplit ungated BlockJS | −0.00997 [−0.01486, −0.00573] | +0.000032 [−0.000286, +0.000337] |

Both CM4IR quality comparisons to ungated BlockJS passed the locked PSNR margin of 0.02 dB and the LPIPS margin of 0.001. The LPIPS result supports noninferiority under that tolerance. Strict equality or zero-increase was not the endpoint. Clean LR MSE averaged 0.00041249 for the validator, 0.00042201 for unsplit ordered and 0.00040814 for unsplit ungated BlockJS. PnP-CM already reached full certification with ordered. Its split policy changed PSNR by −0.00405 dB and LPIPS by +0.000351 relative to unsplit ungated BlockJS. Removing the two Places images with adjacent seed offsets left all locked CM4IR conclusions unchanged. The corresponding PSNR difference against unsplit BlockJS was −0.01001 dB [−0.01503, −0.00560].

112-case audit (`runs/refusals_audit/audit.json`) · Ellipsoid screen (`runs/refusals_audit/ellipsoid_pilot.json`) · Gaussian stress test (`runs/refusals_audit/fission_null.json`) · Frozen independent protocol (`fission_places_lock.json`)

Places summary (`runs/places_fission_scores/summary.json`) · [Per-image scores](../index.csv) (`runs/places_fission_scores/per_image.csv`) · Budget and seed audit (`runs/places_fission_scores/audit.json`)
