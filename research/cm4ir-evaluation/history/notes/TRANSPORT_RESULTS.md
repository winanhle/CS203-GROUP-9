# What the final feedback oracle actually measures

**Decision.** Retain the previously confirmed blind rule. Reject the new directional estimator for promotion. The oracle gain can be replicated by supplying the true sensor-noise direction to a fixed coefficient. An observable estimator that substantially improves sensor-noise prediction makes the decoded image worse. A second experiment isolates the role of signed error structure at equal input power.

Development gates (`TRANSPORT_PROTOCOL.md`) · Derivations and prior-art comparison (`TRANSPORT_THEORY.md`) · Paired effects by image (`runs/transport/summary.json`) · Counterfactuals and fitted policy (`runs/transport/contrasts.json`)

## Design

The experiments use eight AFHQ development images for supervised calibration, two groups of eight Oxford development images for different comparisons and four Places bedrooms. The same identities appear in several related tests. There are 176 recorded trial rows in 84 files including repeated and overlapping observations. Each candidate has a four-call path. The comparisons share prefixes where possible. A bootstrap resamples identities 20,000 times after averaging within-image contrasts. Intervals are descriptive, particularly in the four-image transfer probes. They condition on the fitted parameters and exclude calibration-set uncertainty. Several follow-up contrasts were selected after inspecting development data.

The seven scalar retentions are 0, .25, .5, .75, 1, 1.125 and 1.25. The per-observation best uses true PSNR and is an oracle. The shorter transfer controls for PnP-CM, the earlier CM4IR step, blur and inpainting use 0, .5 and 1. The primary Oxford sweep has two captures per image at σ=.05 and one at .025 and .038. Noise is expressed on [0,1]. Transfer probes use one capture per level. All tests here are synthetic, using the same four-step SR schedule even in the stress tests. This isolates an update under distribution shift and limits conclusions about each task's optimal schedule.

## The oracle advantage depends on the task

| Condition | σ | Axis vs native, dB | Axis vs best scalar, dB | Reflection vs native, dB |
|---|---:|---:|---:|---:|
| Oxford bicubic ×4 | .025 | +.622 | +.148 | −1.804 |
| Oxford bicubic ×4 | .038 | +.666 | +.482 | −5.126 |
| Oxford bicubic ×4 | .050 | +.726 | +.719 | −6.870 |
| Oxford box ×4 | .050 | +.760 | +.570 | −4.342 |
| Places bicubic ×4, Bedroom checkpoint | .050 | +.610 | +.588 | −5.779 |
| Oxford bicubic ×2 | .050 | +.937 | −.294 | −6.052 |
| CM4IR before call three, bicubic ×4 | .050 | −.024 | −.075 | +.137 |
| PnP-CM final momentum, bicubic ×4 | .050 | −.031 | −.031 | +.009 |
| Random half-mask inpainting | .050 | −.506 | −.506 | +.162 |
| Gaussian deblur, width .55, 5 taps | .050 | −.437 | −2.602 | −9.337 |

The high-noise ×4 Oxford gain over best scalar was +.719 [.545, .922] dB, LPIPS −.02177 [−.02666, −.01721] and clean LR MSE reduction 178.37 [132.19, 234.96] ×10⁻⁶. Direct subtraction of the entire true lifted noise instead of the projected feedback gained another .246 dB but increased LPIPS by .02823. Direct subtraction of 75% gained .212 dB with +.02243 LPIPS versus projection. Removing the explicit previous random innovation from the feedback gained .001 dB. In blur, reflecting the aligned part was catastrophic, yet removing the whole measured feedback improved PSNR by 2.165 dB. A large reflection effect alone is insufficient evidence that the projection is optimal. The original and branched solver outputs agreed within .000101 RMS in the transfer audits.

## Falsification by withholding the current feedback coefficient

Estimate the mean projection coefficient on the first eight Oxford identities at σ=.05. On the other eight with two captures each, the constant **−.431442** times the true lifted noise gained **+.68317 dB** over native. The per-image projection gained **+.68167 dB**. Their paired difference was **−.00149 [−.01766, +.00995] dB**, LPIPS **+.00024 [−.00040, +.00094]**. Reflecting the coefficient about the training mean changed PSNR by +.00042 dB relative to constant. Thus the expensive information supplied by the oracle is the direction itself. The null input, earlier trajectory and measurement update remain common to these arms. The experiment tests the incremental value of the current measured coefficient only. Both controls use privileged information.

## Better noise prediction can worsen restoration

Eight clean AFHQ targets at simulated .05 supply supervision. Fit the negative LR sensor noise in four disjoint Fourier rings and two orthogonal color subspaces, with regularized normal equations. The full estimator uses observed high frequencies, three measured prediction residuals, carried noise and three known random innovations. Its coefficients stay fixed across data and test noise. All practical tests have access to the measurement and seed only. The measured error residual ratio is the squared error of the predicted negative lifted noise divided by the squared lifted noise norm. It excludes the final independent injection.

| Oxford ×4 at .05 | Residual ratio | Output ΔPSNR vs native |
|---|---:|---:|
| Native | .505 | 0 |
| Per-band linear carry rescaling | .487 | −.068 |
| High-frequency observation and last residual | .136 | −.325 |
| All measured residuals plus carry and high frequencies | .127 | −.304 |
| Add random innovations | .127 | −.301 |
| Half of final measurement correction | .349 | −.700 |
| Fourier high-pass carry | .581 | −.440 |
| Upper half singular modes | .859 | −.890 |

The full estimator reduced native relative error by approximately **75%**. It lost **.301 [.238, .367] dB**, increased LPIPS by .06557 and increased clean LR MSE by 83.53×10⁻⁶. It lost on all eight images. The same estimator lost .344 dB on box and .323 dB on Places. At .025 on Oxford it lost .468 dB versus native. The full estimator recovered no positive mean PSNR advantage from the diagnostic headroom. The simple spectral controls test particular filters. A matched full NFCDS or FIRE implementation was outside this failed candidate's promotion stage.

## Same singular magnitudes, different restoration errors

On the first eight Oxford images with two captures each, center the fitted input on its true measured coordinates and retain its original null coordinates. Reverse the entire measured error or scramble its singular-coordinate signs, using one deterministic random sign vector per capture. Maximum spread of the four matched input MSEs was **6.90×10⁻⁸** or less. Reversal gained **+.982 [.753, 1.234] dB** over the fitted estimate. Scrambling gained **+1.047 [.824, 1.294] dB**. Both won on 8/8 images. Opposite signs of the scrambled perturbation differed by −.013 [−.041, .010] dB.

The exact output MSE difference between the original error and its negative averaged 349.14×10⁻⁶. For randomized signs it averaged 2.65×10⁻⁶. The corresponding odd response energies were 351.27 and 102.43 ×10⁻⁶. This demonstrates a large signed interaction with output error, and a separate difference in denoiser response magnitude. Matching mode power alone misses both. These interventions require the true clean center. They supply a mechanism diagnostic only.

## Testing output-based calibration

A second supervised AFHQ search compared nine combinations of luminance-like equal-channel and chromatic interpolation weights in {−.5, 0, .5}, a shared weight and the seven scalar retentions. Both simple searches chose native high-noise behavior. The two-weight fit moved halfway toward the fitted sensor estimate in chroma and retained native equal-channel feedback. The deployment rule used the original blind fallback logic below estimated .045. High-noise membership uses the same noisy observation in all arms.

On the second Oxford group at .05, the selected output-calibrated policy gained .334 dB versus the direct sensor estimator but **lost .0343 dB [−.0741, −.0023]** versus the frozen rule. LPIPS changed by −.00235 [−.01398, +.00687] and clean LR MSE increased by 16.21×10⁻⁶. Images 0276 and 0199 lost .140 and .102 dB. The comparison to tuned guidance gave −.0321 dB [−.0721, +.0021]. At .025 the policy exactly reused the frozen rule and gained .217 dB against tuned guidance. This is inherited performance. The high-noise gain and perceptual gates failed.

An RTX 4050 took 5.30 seconds to estimate the linear models and 31.11 seconds for AFHQ output calibration including evaluation, excluding model initialization. Each used 8 images. The fit required 24 prefix calls and output calibration reused those image identities with recomputed prefixes plus 16 predictions per image. No backpropagation or checkpoint training was used. Eight alternating single-image synchronized measurements gave medians of **.775 s frozen and .783 s candidate**, including the implementation's unused diagnostic filters. Timings (`runs/transport/timing.json`)

## Independent evaluation and reviewer decision

128 outcome-sealed COCO val2017 identities passed screening, 64 dogs and 64 couches. Hash order used noncrowd annotations with bounding-box sides ≥96 and minimum image side 256. The screen excluded known COCO IDs, compared resized RGB hashes and 63-bit DCT fingerprints with a six-bit exclusion radius across the 14 historical reference folders, historical COCO confirmation images and new candidates. The two strata test category shift. A cat-trained or bedroom-trained checkpoint can be mismatched here. This is an additional stress cohort. A successful future candidate needs a new in-domain sample as well. The earlier 130 COCO images remain historical. There are no new confirmation scores. Reserve manifest (`runs/transport/reserve/manifest.json`)

1. **Novelty review.** A fixed coefficient reproduces the central oracle effect. Reject a claim of recovered feedback information. The potentially informative finding is the sign-sensitive gap at matched singular magnitudes. Its originality and scope require a broader comparison with covariance-aware samplers.
2. **Mathematics review.** The measured error reduction is real, but does not control nonlinear output risk. Conditional risk and the exact sign contrasts explain the mismatch. Predicting beneficial signs from one image remains unresolved. The observed reversal requires a hidden center.
3. **Experimental review.** A second solver and several operators contradict a universal benefit. Development samples are small, noise is simulated and only one mask and mild blur kernel were tested. The branch controls differ from full competing algorithms. The candidate failed the simple baseline before independent evaluation was justified.

**Verdict.** The evidence rules out promoting the tested estimator. A credible remaining question is whether observable conditional output bias can predict the sign of a useful perturbation after accounting for posterior uncertainty. Any proposed estimator must beat scalar guidance on held images and show transfer before consuming the reserve. The study supports a negative finding and a more precise hypothesis. Submission readiness remains unestablished.

## Reproduction

Use the existing project root and pinned environment. The scripts read the historical fit, verify the old source lock at the first stage and store new artifacts only under research/runs/transport. Completed images are skipped. For a fresh rerun use a separate copy with an empty transport output directory. The reserve script downloads public images and screens identities only.

```powershell
$root='local'
$p="$root/spaq-exif-robustness/.venv312/Scripts/python.exe"
$env:PYTHONPATH="$(Resolve-Path work);$(Resolve-Path work/deps);$(Resolve-Path research)"
foreach ($script in 'transport_probe','transport_estimate','transport_transfer','transport_sign','transport_output','transport_placebo','transport_cost','transport_report','transport_contrasts','reserve_transport') {
    & $p "research/$script.py"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
```
