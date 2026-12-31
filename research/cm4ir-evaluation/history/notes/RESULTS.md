# Results · Ordered Gaussian envelopes for certifying measurement edits

**The locked primary comparison passed.** On 120 previously unused Oxford-IIIT Pet images, low-noise CM4IR, the ordered envelope certified 78 of the **same 120 proposed BlockJS corrections**. The group χ, sphere χ and previous multiscale bounds certified 24, 34 and 29 respectively. At that common LR drift of 0.003125 on [0,1], none of the three controls certified a correction rejected by the ordered bound. The native ordered policy caused no observed clean LR error increases in this stratum.

The scientific contribution is more selective power for a fixed edit and the same nominal false-intervention bound. It is not a claim of a better image estimator. At equal drift, uncensored BlockJS still had better mean PSNR and LPIPS than native ordered selection for primary CM4IR.

## Development decisions and baseline replay

The 24-image high-noise PnP-CM pilot rejected the first analytical pooled-excess hypothesis. Hybrid, group and multiscale each certified 8/24 of the fixed edits, and the sphere certified 0/24. The ordered alternative also missed the high-noise promotion gate at 9/24. Low-noise CM4IR passed the prespecified alternative gate at 15/24 versus 8/24 (group), 11/24 (sphere), and 11/24 (multiscale). Both branches and all thresholds are in the hypothesis record (`HYPOTHESES.md`). Neither pilot used new test images.

The prior exact-lift result was reaggregated from 300 records and replayed on 24 images. The replay reproduced all 48 clip/exact decisions, with maximum clean LR MSE discrepancy of 2.33×10⁻¹⁰. Reported prior lift benefits remain development evidence for this cycle. Baseline audit (`RESEARCH_STATE.md`)

## Frozen fixed-intervention test

One public Oxford test cohort, 120 new identities and ten per breed, was screened against three previously evaluated Oxford cohorts and LSUN Cat. The two conditions use the same image identities and coupled observation and sampler seeds. Both four-evaluation model pipelines share the Cat pretrained checkpoint. No new NN calls were spent in any postprocessor. Bounds apply to realized shifts after a common exact lift. Fixed directions use positive-part BlockJS and a common raw fallback when the direction is degenerate. The primary row had zero fallbacks. High-noise CM4IR had 50 and high-noise PnP-CM had one.

| Restorer and Gaussian σ | Group χ | Sphere χ | Pooled excess | Hybrid | Previous multiscale | Ordered | Native ordered harms |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CM4IR 0.025, primary** | 24 | 34 | 58 | 58 | 29 | **78** | **0/119 edited** |
| PnP-CM 0.025 | 118 | 120 | 120 | 120 | 120 | 120 | 0/120 edited |
| CM4IR 0.075 | 0 | 0 | 0 | 0 | 0 | 0 | 0/4 edited |
| PnP-CM 0.075 | 22 | 0 | 15 | 19 | 19 | 25 | 0/102 edited |

Primary paired coverage improvements were **+45.0 percentage points [34.2, 55.8]** versus group, **+36.7 [26.7, 46.7]** versus sphere, and **+40.8 [30.8, 51.7]** versus multiscale. Brackets are the 98.33% breed-stratified paired bootstrap intervals from the frozen three-comparison family. There was a ceiling on low-noise PnP-CM and a floor on high-noise CM4IR. High-noise PnP-CM gained only three acceptances against group, with an interval reaching zero. The reported fixed-candidate acceptance counts and the native policy's edit counts have separate denominators in interpretation.

*Figure omitted from the public export. Margin versus frequency-group spread, and fixed-candidate coverage*

The left panel shows equal-weight directions at each active group count. The vertical range is limited to highlight the crossings. The ordered bound pays more than per-group χ in the one-group limit. The coverage gain is consistent with dispersed corrections and there is a built-in mathematical dependence of the margin on spread. The resulting correlation is descriptive and is not an independent validation result.

## Native quality and matched drift

Lower LPIPS and clean LR MSE are favorable. Contrasts below are ordered minus the named baseline. Brackets are descriptive 95% paired intervals. LR MSE contrasts are in units of 10⁻⁶.

| Primary CM4IR contrast, σ 0.025 | ΔPSNR dB | ΔLPIPS | Δ clean LR MSE ×10⁶ |
|---|---:|---:|---:|
| Unmodified anchor | +0.06727 [0.05346, 0.08264] | −0.001261 [−0.001573, −0.000997] | −24.843 [−28.819, −21.364] |
| Previous multiscale, native bank | +0.01234 [0.00966, 0.01518] | −0.000230 [−0.000334, −0.000125] | −4.550 [−5.321, −3.800] |
| Sphere χ, native bank | +0.01024 [0.00693, 0.01404] | +0.000143 [0.000031, 0.000261] | −3.432 [−4.392, −2.557] |
| Uncensored BlockJS, native cap | −0.02939 [−0.03223, −0.02656] | +0.000747 [0.000405, 0.001124] | +12.093 [11.387, 12.806] |
| Uncensored BlockJS, equal realized drift | −0.00104 [−0.00175, −0.00038] | +0.000084 [0.000024, 0.000149] | +0.362 [0.119, 0.628] |

Across all 480 prospective image/model/noise combinations, the largest realized drift mismatch with the matched BlockJS control was 1.40×10⁻⁹. No native ordered harm was observed. At high noise CM4IR, uncensored native BlockJS increased clean LR error in 5/120 cases versus zero for ordered, with 70 versus 4 edited images. At low noise CM4IR, the matched BlockJS control also had zero observed harms. Thus the primary data establish an increase in **certified coverage** and do not establish a general observed safety advantage over BlockJS.

The postprocessing bank median ranged from 21.5 to 134.0 ms per image/restorer across prospective runs on RTX 4050 Laptop. These are synchronized wall-clock measurements of the shared bank, matching and all certificate evaluations in this evaluation program, with varying concurrent GPU load. Peak allocated PyTorch memory was 0.93 GiB or less including the VGG judge and tensors. Incremental standalone time and energy for ordered selection were not isolated.

*Figure omitted from the public export. One newly certifiable edit and an equal-drift perceptual loss*

**Case 0072, Persian.** Selected as the median group spread among ordered-only approvals against all three primary controls. The fixed intervention lowers clean LR MSE by 26.15×10⁻⁶. The ordered upper bound is −2.51×10⁻⁶, whereas group, sphere and multiscale give positive bounds. Case 0009 was selected retrospectively for the largest LPIPS disadvantage against matched BlockJS in the primary cell. Ordered has +0.001694 LPIPS and +0.638×10⁻⁶ clean LR MSE relative to matched BlockJS. Each error map is right-hand edit minus left-hand output, with separate visualization scales. Blue indicates lower local squared error.

## Transfer and noise stress

- **LSUN Cat bicubic, 300 archived images, σ=0.05.** This is a development transfer using a different image source and overlapping operator. We used the same Cat checkpoint and ordinary pseudoinverse plus clipping. Relative to multiscale using the same candidate bank, ordered changed PnP-CM by +0.02061 dB [0.01630, 0.02559] and −12.42×10⁻⁶ clean LR MSE. For CM4IR it edited fewer images (54 versus 68) and clean LR MSE was worse by +0.109×10⁻⁶ [0.036, 0.183]. No LPIPS or fixed-equal-drift endpoint was collected for this transfer.
- **Gaussian simulation, 30,000 independent validation draws.** The joint ordered noise event covered 95.16% [94.91, 95.40] with the correctly specified variance. There were zero accepted harmful edits in the simulated perfect-anchor stress with correctly specified noise. This is empirical validation alongside the mathematical guarantee, not a replacement for it.
- **Misspecification.** Under 15% higher low-band standard deviation with unchanged high-band variance, the white-noise ordered event covered 9/30,000 and accepted 8,764 harmful corrections of the adversarial perfect anchor. Replacing the nominal covariance by the known simulation covariance restored 28,549/30,000 event coverage and zero observed harmful acceptances on the same draws. Underestimating variance scale should be treated as a substantive failure, not just a calibration caveat.

## Evidence

Low-noise summaries (`runs/final025/summary.json`) · High-noise summaries (`runs/final075/summary.json`) · [Low-noise paired scores](../index.csv) (`runs/final025/per_image.csv`) · [High-noise paired scores](../index.csv) (`runs/final075/per_image.csv`) · [Bicubic scores](../index.csv) (`runs/bicubic-full/per_image.csv`) · Simulation (`runs/noise_simulation.json`) · Oracle covariance stress (`runs/whitening_stress.json`) · Case selection (`runs/cases.json`)
