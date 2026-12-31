# When a better estimate worsens a four-call reconstruction

The earlier fitted sensor estimate reduced measurement-noise prediction error but cost .301 dB after the last denoiser. New interventions identify the cause on Oxford. The full correction moves the output far enough that the **squared displacement overwhelms a favorable signed interaction**. A local metric captures this sign for the fitted direction, yet overpredicts the loss magnitude by a factor of about 3.7. On other operators even its sign can fail.

Protocol (`GEOMETRY_PROTOCOL.md`) · Hypothesis ledger (`GEOMETRY_LEDGER.md`) · Derivations and prior art (`GEOMETRY_THEORY.md`) · Per-image results and paired intervals (`runs/geometry/summary.json`)

*Figure omitted from the public export. Dose and operator controls*

## Decomposition at the native input

Eight Oxford development identities, each with two observation seeds at σ=.05, use the previously fitted AFHQ estimator. Average each identity's captures before bootstrapping 20,000 times. Prediction agreement counts captures and describes the selected directions. Intervals are conditional on these checkpoints and do not cover training variability or multiple exploratory comparisons.

| Dose | First order | Local metric term | Remainder | Actual ΔMSE | Mean absolute approximation error |
|---:|---:|---:|---:|---:|---:|
| .05 | −1.74 | 1.27 | −.04 | −.51 | .19 |
| .125 | −4.35 | 7.93 | −1.25 | +2.32 | 1.48 |
| .5 | −17.41 | 126.80 | −61.44 | +47.95 | 61.44 |
| 1 | −34.82 | 507.20 | −344.43 | +127.95 | 344.43 |

All entries use MSE ×10⁶. The .05 central difference also estimates the metric. Its mean absolute slope discrepancy from reverse mode was .86 ×10⁻⁶. At the full dose, first order predicted the correct sign in 2/16 captures. Including the local metric gave 16/16 correct signs. Every full fitted correction was harmful, so a constant harmful label also achieves that score. At .125, where effects have mixed signs, the linear and quadratic predictions agreed with 9/16 and 16/16 outcomes respectively. These use true HR error in the linear term.

The exact full-dose signed interaction was −10.37 and the response energy +138.32. Measured output coordinates accounted for +115.18 of the net +127.95 change, leaving +12.77 in the null space. The null response energy alone was 24.36. Cross-subspace coupling contributed but was secondary. The estimated Gauss–Newton term alone strongly overstated the response. The remainder includes nonlinear response, finite-difference error and low-precision arithmetic.

Equal input norm produced full-dose output response energies of 676.8 for random range directions and 7.86 for random null directions. Scrambling the fitted **intervention** signs in operator coordinates gave 529.31. The earlier sign experiment randomized the **error about a clean center**. These distinct interventions explain the apparent reversal of the randomization effect. A fixed power spectrum is insufficient to predict the network response. Spatial structure, inter-channel coupling and departures from typical denoiser inputs can co-vary here. No independent causal attribution to distribution shift follows.

## Information and compute frontier

| Available information, σ=.05 | Matched comparison | PSNR change in dB | LPIPS change |
|---|---|---:|---:|
| Clean HR projected gradient, dose .125 | Native | +.437 [.319, .565] | −.01359 |
| Clean HR projected gradient, dose 1 | Native | −.539 [−1.493, .095] | −.02609 |
| Noisy LR projected gradient, dose .125 | Native | −.163 [−.302, −.066] | +.00040 |
| Noisy LR projected gradient, dose 1 | Native | −4.303 [−5.669, −3.029] | +.15289 |
| Fitted sensor estimate, dose .125 | Native | +.003 [−.005, .012] | +.00757 |
| Fitted sensor estimate, dose 1 | Native | −.301 [−.371, −.238] | +.06584 |

The clean and noisy gradient comparisons each require five predictions and one reverse pass for a single choice, with projected direction normalized to the observable fitted-step norm. The target-free branch uses the earlier supervised noise fit for that scale. Neither exact differentiation nor a favorable first-order interaction guarantees a useful step. The target-dependent and sensor-axis controls are privileged diagnostics.

## Transfer with eight images per condition

The next test changes one history term toward its projection onto the true sensor axis. Each row uses the same eight images and one matched observation seed at .05. All use the original stress schedule, including a 50% random mask and a mild 5-tap Gaussian blur of width .55. The PnP-CM intervention acts on incremental primal-dual momentum. The earlier intervention propagates through two subsequent predictions. We reproduce the prior local solver equations and use matched inputs. We did not separately tune restoration schedules for the stress tasks.

| Condition | ΔPSNR vs native, 95% CI | Signed interaction | Energy | ΔMSE | Local sign correct |
|---|---:|---:|---:|---:|---:|
| Bicubic ×4 | +.717 [.546, .916] | −326.4 | 78.6 | −247.7 | 8/8 |
| Box ×4 | +.680 [.525, .857] | −371.7 | 97.2 | −274.4 | 8/8 |
| Bicubic ×2 | +.829 [.491, 1.083] | −474.5 | 201.6 | −272.8 | 3/8 |
| Inpainting | −.214 [−.658, .293] | −399.0 | 283.3 | −115.7 | 6/8 |
| Deblur | −.288 [−1.119, .603] | −784.5 | 732.7 | −51.8 | 5/8 |
| Before call three | −.034 [−.071, .007] | −15.9 | 30.7 | +14.8 | 7/8 |
| PnP-CM momentum | −.023 [−.032, −.016] | +11.9 | .1 | +12.0 | 8/8 |

The last three numerical error columns before sign accuracy use MSE ×10⁶. PSNR averages logarithmic relative changes. Inpainting and blur have negative average PSNR and negative average MSE changes because images have different reference errors and heterogeneous effects. On bicubic ×2 the mean first-order and metric terms nearly cancel (−421.5 and +422.6) and the remainder dominates (−274.0). Before call three the final signed benefit is too small. PnP-CM produces almost no squared displacement and a harmful cross term. Operator, step and solver all matter to the tested response.

## Matched four-call policy test

Eight AFHQ images provided calibration labels. The other eight Oxford development images used distinct noise draws from the derivative cohort. They are held apart from the fit and have been used in earlier development. The candidate coefficients were saved before scoring. All results below compare to the previous frozen blind policy at σ=.05. Positive ΔSSIM and negative ΔLPIPS and ΔLR MSE favor the candidate. SSIM uses RGB, valid 11×11 Gaussian windows with standard deviation 1.5. LPIPS uses VGG.

| Basis and fit target | ΔPSNR, 95% CI | ΔSSIM | ΔLPIPS | Clean ΔLR MSE ×10⁶ |
|---|---:|---:|---:|---:|
| Conventional residuals, input | −.306 [−.335, −.275] | −.01289 | +.03675 | +122 |
| Conventional residuals, output | **+.0354 [.0294, .0439]** | **+.00177** | **−.00475** | **−13.48** |
| Spatial and color, input | −.087 [−.102, −.070] | −.00556 | +.01346 | +26 |
| Spatial and color, output | +.0078 [.0039, .0120] | +.00098 | −.00313 | −3.84 |

The output-fit conventional arm won 8/8 against frozen, with worst gain +.026 dB. It gained +.0376 [.0257, .0514] dB versus tuned guidance and +.0226 [.0121, .0303] versus a seven-retention per-image PSNR oracle, with one loss of .011 dB to the oracle. This shows that the choice of supervision mattered more than the additional spatial structure in these two bases. It misses the .10 dB practical gate. At .038, only three blind estimates triggered the new branch. It gained .0272 dB versus frozen, lost .0023 versus tuned and lost .0626 against the scalar oracle. The worst transition loss versus tuned was .092 dB. At .025 all arms used the historical policy and exactly tied it. The +.2174 dB over tuned guidance at that level was inherited.

## Transfer, runtime and reference controls

Using the unchanged AFHQ coefficients at .05, the conventional output fit improved over frozen by +.0609 [.0474, .0765] dB on box ×4 (8/8 wins, LPIPS −.00385, SSIM +.00252, clean LR MSE −27×10⁻⁶) and +.0308 [.0174, .0468] on Places bedrooms with a Bedroom checkpoint (6/6 wins, LPIPS −.00447, SSIM +.00181, clean LR MSE −10×10⁻⁶). Against tuned guidance those gains were +.0607 and +.0230 dB. One Places image lost .0163 dB against tuned. The spatial output fit improved by .0480 and .0145 dB versus frozen. The eight box images reuse Oxford identities. These are small development cohorts.

Eight synchronized RTX 4050 timings gave median .776 s frozen, .781 s conventional output and .782 s spatial output. Each has four backbone calls, zero backward passes and no auxiliary learned network. Peak allocated PyTorch GPU memory was 1.61 GB for each. Standalone PSNR differed from branch-batched scoring by at most .000048 dB. Input and output coefficients were learned together in 31.25 seconds on eight AFHQ images, with 160 forward predictions and no gradients. The geometry decomposition took 201.77 seconds with system-memory activation offload and peak allocated GPU memory of 2.86 GB.

## Higher-compute projected risk selection

| Selector vs frozen | σ=.038 PSNR change | σ=.050 PSNR change |
|---|---:|---:|
| Naive observed residual | +.0071 | −1.6723 |
| True scale, projected Stein score | +.0881 [.0280, .1618] | +.0097 [−.0012, .0265] |
| Blind projected Stein score | +.0107 [−.0332, .0564] | 0 |
| 90% of blind scale | +.0695 | −.0145 |
| 110% of blind scale | −.0726 | 0 |
| Best PSNR among five actions | +.0898 | +.0128 |

Known-scale selection reduced transition LPIPS by .01219. The blind change was +.00016 and the worst PSNR loss was .078 dB. A 10% upward perturbation increased LPIPS by .00994 and the worst PSNR loss reached .194 dB. The full five-action optimum at .038 was **the same .25 retention on every image**. That fixed choice lost .620 dB at .05. This distinguishes knowing the noise regime from successful within-regime adaptation. The selector cost a median 4.626 seconds, 24 forward predictions, zero backward passes and 2.84 GB peak allocated memory.

## Review and decision

- **Novelty.** Curvature-aware guidance, conditional risk and fitted schedules have substantial precedent. The most effective tested basis was a conventional residual combination. The evidence supports keeping it as a control. A claim of a new general solver would be premature.
- **Mathematics.** The finite identity is exact. The local predictor uses clean error for diagnosis, and curvature and numerical differences remain entangled. The sign result at ×2 refutes uniform local accuracy. The derivatives do not identify the unobserved posterior mean.
- **Fairness.** Equal-capacity calibration and a scalar oracle strengthen the comparison. Eight-image probes, a single stress schedule and one blur and mask limit generality. We evaluated adaptations of measurement-gradient and projected-risk ideas. The study establishes no superiority over full external solvers.

The efficient high-noise method missed the practical threshold. Preserve the previously confirmed baseline. The remaining empirical gap is predicting the **signed finite-dose output interaction** without clean data, with demonstrable gains over the conventional output-calibrated control. No confirmation was triggered. The prior COCO result remains historical and the 128-image reserve was excluded.

## Cost accounting and replay

The scored records contain 800 core predictions with 32 reverse passes, 480 transfer predictions, 160 calibration predictions, 480 policy predictions, 384 projected-risk predictions, 96 standalone timing predictions and 182 transfer-policy predictions. This totals 2,582 individual backbone predictions counting batched images separately. LPIPS is an evaluation metric and excluded from inference counts. A stopped first attempt at the memory-intensive derivative calculation saved no results. Its partial work is excluded from these totals. System-memory offload resolved the issue.

From the existing project root run the following. Scripts resume at completed image or capture files. Keep calibration and output directories paired. Use an isolated copy for a fresh rerun. Audit and source hashes (`runs/geometry/audit.json`)

```powershell
$root='local'
$p="$root/spaq-exif-robustness/.venv312/Scripts/python.exe"
$env:PYTHONPATH="$(Resolve-Path work);$(Resolve-Path work/deps);$(Resolve-Path research)"
foreach ($name in 'geometry_probe','geometry_transfer','geometry_policy','geometry_sure','geometry_replay','geometry_stats','plot_geometry','geometry_audit') {
    & $p "research/$name.py"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
```
