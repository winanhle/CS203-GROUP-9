# Selective neural prior evaluation

Mathematics and prior art (`SELECTIVE_THEORY.md`) · Full numerical tables (`SELECTIVE_TABLES.md`) · Replay and provenance (`SELECTIVE_REPLAY.md`) · Experiment ledger (`EXPERIMENT_LEDGER.jsonl`)

## What was actually reproduced

We downloaded the authors' EMA 1175000 CelebA-HQ checkpoint and all 300 distinct RGB validation images. We ran the pinned PnP-CM function with the published four-step configuration, mask and operators on a subset. No model was retrained. The separate maskable implementation had maximum pixel difference zero against the unmodified sampling function for the 12 pilot image-task pairs at both two and four calls. The paired RNG is controlled externally. The public driver reloads hyperparameters from the task YAML, so directly changing a command-line iteration flag would not suffice.

[The paper's Table 5](https://arxiv.org/html/2509.22736v2) lists two-call PSNRs of 26.99, 28.78 and 28.91 dB for SR, blur and inpainting at σ=.05. Neither the inspected paper nor the pinned task files provide a separate complete two-call parameter vector for these three tasks. Our direct K=2 run uses the first two offsets and a shortened penalty grid. Its large deficit for blur and inpainting makes it unsuitable as the only comparator. We report the published numbers only as context. The same local solver was tuned on disjoint images with 28 candidate entries. No outcome from the paper is treated as a paired observation.

Development uses four tuning images followed by six more for exhaustive allocation and fusion screening, each across all tasks. The locked readout uses 60 different CelebA-HQ images, 20 per task. A separate six-image Bedroom transfer uses an existing checkpoint on previously evaluated data. This first study covers 76 distinct images. A subsequent calibration comparison adds 16 new faces for a total of 92 images across the two studies. No all-300 or independent benchmark claim is made. The 128 COCO images remained outside the pipeline.

## Allocation and mechanism

Each entry below is a four-iteration mask. A one denotes an active neural evaluation and a zero denotes deterministic clipped data and dual continuation. All 16 masks were executed per development case, sharing exact prefixes. The all-zero path is a diagnostic. Each of the four active budgets uses the fixed mask selected by mean PSNR on the six placement images per task.

| Task | One | Two | Three | Four | Largest oracle margin within budget |
|---|---|---|---|---|---:|
| SR | 1000 | 1100 | 1110 | 1111 | 0 |
| Blur | 1000 | 1100 | 1101 | 1111 | .00089 dB |
| Mask | 0100 | 1100 | 1101 | 1111 | 0 |

The best placement changes by operator. A clean per-image selector has negligible room within this menu on these images. No classifier was trained. The inpainting median initialization already matches the visible samples, giving essentially zero first data displacement. A single neural evaluation is most valuable at step two there. A selection using only the earliest available call would miss this effect.

*Figure omitted from the public export. Single deletion diagnostics*

| Task | ΔPSNR dropping calls 1 / 2 / 3 / 4 separately (dB) | Call 3 local RMS | Call 3 final / local | Call 3 displacement cost / signed interaction ×10⁶ |
|---|---|---:|---:|---:|
| SR | −3.055 / −1.044 / −.060 / −.056 | .00436 | .800 | 12.17 / 14.65 |
| Blur | −7.621 / −1.477 / −.060 / −.063 | .00433 | .778 | 11.34 / 6.84 |
| Mask | −.903 / −1.770 / −.153 / −.180 | .00598 | .665 | 15.82 / 30.67 |

No measured single-deletion displacement grew in RMS between the omitted call and the final output on this panel. Inpainting has the strongest attenuation among the three tasks at call three and still loses the most PSNR. Correlation of the displacement with the underlying error materially changes the cost. The mean cosine between the third and fourth joint corrections is .128 for SR, .094 for blur and .558 for inpainting. Full stage diagnostics including measurement residuals, dual and momentum are available for SR (`RESULTS/selective/mechanism-sr.json`), blur (`RESULTS/selective/mechanism-blur.json`) and inpainting (`RESULTS/selective/mechanism-mask.json`).

Leaving the last two artificial draws in place while removing the prior lost another .113, .156 and .138 dB relative to skipping both. Removing only late momentum or resetting the dual after iteration three changed the analytic completion by at most .005 dB on average per task. The prior study's simple proximal approximation removed earlier extrapolation as well. Those effects should not be attributed to the last two dual updates alone.

## Results on different images

*Figure omitted from the public export. Cost, quality and paired changes*

Median solver time on the RTX 4050 fell from 1.29 s for four evaluations to .65 s for two and about .97 s for three. The previous 775 ms figure used another experimental setup. Use only within-run ratios. The benchmark includes a hook counting calls, randomized execution order and GPU synchronization on three images per task. Tables (`SELECTIVE_TABLES.md`) include inclusive timings, SSIM, memory, tails and failure identities. Uncertainty uses 20,000 paired bootstrap resamples of images. The first study uses one noise draw per image and is exploratory. There is no noninferiority claim.

| Two neural calls, four analytical steps | ΔPSNR vs author 4 [95%] | ΔLPIPS vs author 4 | ΔPSNR vs tuned 2 | ΔPSNR vs stop after 2 |
|---|---:|---:|---:|---:|
| SR | −.174 [−.201,−.147] | +.0046 | −.419 | +.107 |
| Blur | −.171 [−.189,−.154] | +.0053 | −.179 | −.015 |
| Mask | −.481 [−.567,−.401] | +.0384 | −.414 | −.168 |

This two-call policy lost PSNR against both the four-call and retuned two-call solvers on all 60 images. Relative to tuned two it improved average LPIPS for SR and blur and worsened it for masks. On inpainting, stopping at the second prediction beat completion on both average metrics. There is no general twofold acceleration at preserved quality.

## Three-call compression

The PSNR-selected three-call variant gained .066, .103 and .082 dB over four calls on SR, blur and inpainting. All 60 PSNR changes were positive but mean LPIPS rose by .0053, .0095 and .0121. The proposed signed transfer correction minus simple doubling was +.0049, −.0002 and −.0044 dB. This control eliminates a strong algorithmic claim for the transfer correction.

The variance-summed deterministic call relative to four calls changed PSNR by +.010, +.039 and −.022 dB and LPIPS by +.0035, +.0050 and +.0009. Against the initial five-setting tuned three-call grid on inpainting it gained .1165 [.0861,.1512] dB with LPIPS −.0215 [−.0268,−.0163]. This promising comparison motivated a stricter test of whether the same benefit can be obtained simply by changing the final conditioning level.

We then kept the fourth Gaussian draw at its original amplitude and used the root-sum-square CM conditioning. Relative to four calls, this stochastic variant changed PSNR by −.0180, −.0043 and −.0544 dB and LPIPS by +.0010, +.0017 and −.0003. Relative to the initial three-call search, it gained .0633, .0578 and .0842 dB. The important control was a conventional three-iteration run with the same final CM conditioning and Gaussian draw, using the first three original penalty logits. The extra analytical step then contributed only the following differences.

| Task | ΔPSNR of four vs three analytical steps at three calls [95%] | ΔLPIPS |
|---|---:|---:|
| SR | +.01182 [.00973,.01383] | +.00075 |
| Blur | +.00318 [.00010,.00651] | −.00120 |
| Mask | −.00163 [−.00524,.00171] | −.00193 |

Ordinary schedule tuning recovers most of the apparent PSNR benefit. This comparison was added after inspecting some of the readout. It argues against a large effect of continuing analytical optimization in this setting. It cannot establish equivalence.

## Transfer and checkpoint order

The Bedroom transfer (`RESULTS/selective/held-bed.json`) reproduces the near-tie on six previously used scenes. With face task parameters, 1100 versus four calls changes PSNR by −.0039 [−.0141,.0040] dB and LPIPS by +.0029. Tuned two versus four changes PSNR by +.0559 and LPIPS by −.0048. Adapted CM4IR at four calls beats the transferred four-call PnP configuration by 1.3453 dB and .0508 LPIPS. The original near-tie was conditional on the checkpoint, imagery and schedule.

We asked whether two different priors perform the same operation late in restoration. The first two predictions, extrapolated state, dual and draws were retained exactly. On the first six SR faces (`RESULTS/selective/cross-sr.json`), switching to Bedroom at calls three and four gained .1578 [.1396,.1777] dB but worsened LPIPS by .0036 [.0001,.0076]. RMS departure from omitting both calls increased from .00663 to .01123. The reverse swap on six bedrooms (`RESULTS/selective/cross-bed.json`) gained only .0084 [−.0017,.0214] dB, with LPIPS +.0012. Departure increased from .00426 to .00509.

The factorial check (`RESULTS/selective/factorial.json`) used the remaining 14 already-scored SR faces. F and B designate the face and Bedroom checkpoints. Each letter covers a pair of neural calls.

| Contrast | ΔPSNR in dB | Interpretation |
|---|---:|---|
| FB − FF | +.2125 [.1791,.2448] | 14/14 improved, LPIPS +.00187 [−.00147,.00490] |
| BB − FF | −1.1868 [−1.482,−.9275] | Bedroom throughout also worsens LPIPS by .07504 |
| BF − FF | −1.1838 | Changing the late calls back barely rescues the wrong prefix |
| BB − BF | −.0030 [−.0108,.0043] | Little late checkpoint effect after a Bedroom prefix |
| (FB − FF) − (BB − BF) | +.2155 [.1835,.2472] | Checkpoint effect depends on the prefix |

We then replaced only the last active call after 110 on the same 20 SR inputs (`RESULTS/selective/cross3.json`). The network at that call changed, with all other operations held fixed. Each option won PSNR on 20/20 images.

| Final call | ΔPSNR vs corresponding face prior [95%] | ΔLPIPS vs face | ΔPSNR vs author four | ΔLPIPS vs author four |
|---|---:|---:|---:|---:|
| Deterministic | +.1825 [.1584,.2069] | ≈0 | +.1459 | +.0027 |
| Stochastic, summed variance | +.1943 [.1686,.2208] | +.0013 | +.1764 | +.0023 |
| Deterministic, summed variance | +.1805 [.1564,.2052] | +.0004 | +.1902 | +.0039 |

The last row still loses .0547 dB to tuned two on all 20 images while improving LPIPS by .0145 on average. These are exploratory comparisons on reused inputs. The checkpoint swaps used offline blocks and cannot support a latency claim. Changing the checkpoint changes many aspects of the model simultaneously. [eDiff-I](https://arxiv.org/abs/2211.01324) already trains experts for different stages of diffusion. The narrower observation is that a poor standalone checkpoint can contribute a useful late correction in this particular inverse solver. The next control tests sensitivity to scalar calibration.

## Equal calibration on previously unscored faces

We fixed the comparison (`RESULTS/selective_calibration/protocol.json`) before scoring 16 additional CelebA-HQ faces on bicubic ×4. Each image has two independent sets of measurement and solver randomness. Both arms start with two face predictions and continue through one clipped analytical update. We vary only the conditioning s of the fourth iteration, with its injected noise held at t. This decoupling matters because the model input and its boundary weights respond to s even if the variance of injected noise does not change. See the CM equation (`SELECTIVE_THEORY.md`).

Each checkpoint received the same grid of multipliers {1, √2, 2, 3, 4, 6, 8} on the same six tuning faces. Mean PSNR selected 6× for Face and 8× for Bedroom. Mean LPIPS selected 1× for each. The Bedroom PSNR optimum within this grid lies at the upper boundary, so the population optimum is unknown. The choices (`RESULTS/selective_calibration/choice.json`) were locked before scoring the new faces. PSNR-selected Bedroom minus PSNR-selected Face is the primary comparison. We average draws before resampling 16 images. The supplemental no-extra-step control uses the same 6× last conditioning in an ordinary three-step solver.

*Figure omitted from the public export. Last-call calibration on development and different images*
| Method | Calls / steps | PSNR | SSIM | LPIPS | Noisy RMS | Solver / inclusive ms |
|---|---:|---:|---:|---:|---:|---:|
| Author four | 4 / 4 | 27.6810 | .74810 | .27607 | .04745 | 1284 / 1300 |
| Tuned two | 2 / 2 | 27.9420 | .75926 | .30471 | .04826 | 641 / 657 |
| Face 1× | 3 / 4 | 27.6044 | .73639 | .27730 | .04723 | 964 / 979 |
| Bedroom 1× | 3 / 4 | 27.8211 | .76724 | .27855 | .04755 | 973 / 989 |
| Face 6× | 3 / 4 | 27.9853 | .77989 | .29230 | .04952 | 975 / 991 |
| Bedroom 8× | 3 / 4 | 28.0199 | .78600 | .29797 | .04992 | 967 / 981 |
| Ordinary Face 6× | 3 / 3 | 27.9595 | .77932 | .29268 | .04979 | 996 / separate run |

The first six rows use both models resident and four randomized standalone timing samples per arm. Peak GPU allocation was 4.85 GB including the metric network. Ordinary Face ran separately over 32 draws at 2.74 GB. Small latency differences between these passes are uninterpretable. The image records and intervals (`RESULTS/selective_calibration/summary.json`) and matched schedule results (`RESULTS/selective_calibration/schedule_results.json`) include all pairings used below.

| Paired change | ΔPSNR [95%] | ΔLPIPS [95%] | PSNR wins |
|---|---:|---:|---:|
| Bedroom 1× − Face 1× | +.2167 [.1836,.2569] | +.00125 [−.00045,.00291] | 16/16 |
| Bedroom 8× − Face 6× | +.0346 [.0194,.0551] | +.00568 [.00353,.00791] | 15/16 |
| Face 6× − author four | +.3043 [.2577,.3657] | +.01623 [.00925,.02283] | 16/16 |
| Face 6× − tuned two | +.0433 [.0258,.0612] | −.01241 [−.02146,−.00227] | 14/16 |
| Face 6× − ordinary Face 6× | +.0257 [.0229,.0284] | −.00038 [−.00073,.00020] | 16/16 |
| Bedroom 1× − author four | +.1401 [.1167,.1706] | +.00249 [.00079,.00410] | 16/16 |

The primary difference was +.0309 and +.0383 dB in the two draws. Equal calibration reduced the observed PSNR gap by about 84%. The remaining advantage coincided with worse LPIPS. The single PSNR loss was local image (−.0016 dB). The largest LPIPS penalty was on local image (+.0155). A second checkpoint is hard to justify on this evidence. A comparable setting of the conditioning parameter across checkpoints does not imply comparable denoising action.

The one-model three-call scheme is a useful intermediate operating point. It outperformed tuned two in both means at about 52% more solver time, yet its LPIPS increase relative to author four reached .0428 on local image. The ordinary three-step control already recovered .2786 of the .3043 dB gain over four. The extra analytical update improved PSNR on every image by .0143 dB or more and reduced noisy residual RMS by .000268 on average. Its mean LPIPS change remains uncertain, with a worst increase of .0037 on local image. This is a small, measurable effect conditional on the schedule and task.

## Decision

Reject the proposed twofold quality-preserving acceleration as a general claim. Retain the signed propagation diagnostic and the calibrated three-call operating point for future comparisons. Neither an image-adaptive network nor an expert-switching algorithm is warranted. No quality margin was prespecified and no equivalence claim follows from an interval crossing zero.

The strongest unresolved question is whether an extra measurement update can provide a material benefit after the conventional solver is allowed equally strong terminal conditioning at matched perceptual quality. The direct control here leaves only .026 dB for bicubic SR. A defensible positive claim would require this effect to grow or replicate at matched LPIPS under different operators and noise levels. Existing results do not justify advancing to a conference manuscript or opening the COCO reserve. The pinned release did not identify a full published two-call schedule. Cross-method validation is limited to adapted CM4IR and a single-CM baseline. LIST, CoSIGN and other accelerated PnP methods were reviewed, without head-to-head runs.

The first audit (`RESULTS/selective/audit.json`) records 3,988 model calls. Equal calibration adds 504 and the matched schedule adds 96, for 4,588 across 12 recorded stages with shared prefixes. These are executed calls, including controls and repeated timing runs. Individual proposed reconstructions still cost the stated 1–4 calls. Recorded stage seconds cover different timed sections and should not be summed as deployment latency. The ledger (`EXPERIMENT_LEDGER.jsonl`) and replay (`SELECTIVE_REPLAY.md`) record the corresponding inputs and code.
