# When matched inverse solvers are evaluated on the wrong blur

All paired comparisons (`LANDSCAPE_TABLES.md`) · Mechanism and references (`LANDSCAPE_THEORY.md`) · Reproduction (`LANDSCAPE_REPLAY.md`) · Experiment records (`RESULTS/landscape`) · Cost and hash audit (`RESULTS/landscape/audit.json`)

## Research decision

Prioritize **whether solver rankings survive independent verification of the forward operator**. A permutation of the same singular values can change which image structures are measurable. In the tested RGB blur implementations the simulator and solver can agree with one another, pass an adjoint check, and nevertheless implement a substantially different blur from the specified kernel. A benchmark audit is justified. A general restoration method or a CVPR-ready paper has not been established.

The previous skipping and checkpoint-switching directions are archived. No historical outputs were replaced. The 128 reserved COCO identities and the 214 unused CelebA-HQ identities were excluded.

*Figure omitted from the public export. Frontier, mechanism and kernel transfer*

## What was compared

We ran the official CM4IR and PnP-CM samplers, a matched DPIR implementation with the original DRUNet, and the official CARD sampler operating in DDRM and covariance-aware modes. The initial 18 images comprise six LSUN Bedroom, six previously evaluated CelebA-HQ and six Kodak images. Each image underwent bicubic ×4 and deblurring at σ=.025 and .05, yielding 72 paired cases. An additional diffusion panel used four Kodak images. A separate transfer test used the remaining 16 Kodak images. Sensor tests used 16 dark frames and 16 indoor high/zero exposure pairs from CIN-D, including calibration and inspection data. All samples are development evidence. The protocol (`LANDSCAPE_REPLAY.md`) specifies exactly where schedules, precision and operators differ from the authors' settings.

### Selected operating points

| Condition | Method | Calls | Median ms | PSNR | SSIM | LPIPS | Clean measurement RMS |
|---|---|---:|---:|---:|---:|---:|---:|
| SR, .05, 12 images | CM4IR | 4 | 804 | 25.270 | .665 | .394 | .0219 |
| Same | PnP-CM | 4 | 794 | 24.426 | .621 | .415 | .0280 |
| Same | DPIR | 24 | 774 | 25.395 | .670 | .449 | .0202 |
| Physical blur, .05, 18 images | CM4IR | 4 | 805 | 26.813 | .705 | .340 | .0198 |
| Same | CM4IR with commented offsets | 4 | 803 | 26.931 | .732 | .319 | .0206 |
| Same | PnP-CM | 4 | 794 | 27.574 | .754 | .295 | .0120 |
| Same | DPIR | 4 | 127 | 28.766 | .797 | .320 | .0088 |
| Same | DPIR | 8 | 256 | 29.062 | .806 | .319 | .0086 |

For SR, 24 DRUNet calls and four large CM calls took similar time. The PSNR advantage of DPIR coincided with worse LPIPS. In physical blur the four-call DPIR and offset CM4IR mean LPIPS values differed by .0015, with DPIR 6.3 times faster and 1.84 dB higher. This is an observed pair of nearby operating points. No equivalence margin was tested. At σ=.025 the eight-call DPIR and PnP-CM attained LPIPS .2704 and .2685, with PSNR 30.519 and 28.385 respectively. The reference differences show why more neural calls need not mean more computation. Transferred task settings, including the absence of a Bedroom-specific PnP YAML, limit claims about individual methods.

## Candidate 1 · Benchmark validity under identical singular spectra

**Controlled result.** Twelve images received the same additive noise, solver draws, schedules, precision and singular vectors. We changed the assignment of singular values to interleaved RGB coefficients in both forward generation and reconstruction. Each change below is the aligned result minus the released implementation. The singular-value multiset and cutoff were identical. The measurement itself changes, so these are changes in benchmark difficulty.

| Method | ΔPSNR in dB [95%] | ΔLPIPS [95%] | PSNR wins |
|---|---:|---:|---:|
| CM4IR | +.428 [.062,.736] | −.0013 [−.0245,.0235] | 11/12 |
| PnP-CM | +1.204 [1.002,1.448] | −.0450 [−.0625,−.0278] | 12/12 |
| DPIR | +1.437 [1.190,1.712] | −.0495 [−.0565,−.0423] | 12/12 |

The paired difference of differences (`RESULTS/landscape/interactions.json`) is central. CM4IR minus PnP-CM changes from +.057 to −.719 dB, a shift of −.776 [−1.106,−.508] dB. The shifts by domain are −.853 on bedrooms, −.723 on faces and −.752 on Kodak. Both individual PSNR gaps have intervals crossing zero. Only one individual PSNR winner changes, Bedroom 49. The mean change reflects the magnitudes of wins and losses. The LPIPS gap changes by +.0437 [.0153,.0699] and the winner changes on eight images. The four unchanged LPIPS cases are face positions 32 and 43 and Kodak 08 and 13. The CM4IR layout effect itself is negative on Kodak 04 at −1.199 dB.

Layout correction reduces the RMS difference between the two clean measurement implementations from .02534 to .000223. Moving from the aligned cutoff version to double-factorized, untruncated spatial convolution changes PSNR by −.060, +.003 and +.005 dB respectively. Generating physical measurements while reconstructing with the released operator is a different failure. Relative to using the matching physical inverse, it loses 5.362, 4.306 and 6.519 dB respectively. All 12 images lose in all three methods. Neither comparison alone establishes what any original paper used internally.

**Mechanism and prototype.** The CPU audit evaluated five pinned public Deblurring classes. In CM4IR and PnP-CM, 63.65% of impulse energy fell outside the nominal 5×5 support at 256 pixels. The normalized adjoint discrepancy was about 1.2 × 10⁻⁹. The independent probe implementation (`landscape_probe.py`) measures discrepancy against spatial convolution before spending any neural calls. The derivation and source links (`LANDSCAPE_THEORY.md`) explain why equal spectra and valid adjoints can hide this error. Gaussian probing is established. The empirical finding concerns the effect of this failure on comparative evaluation.

A diagonal reference model gave predicted mean changes of +1.14 and +1.24 dB at .025 and .05. The corresponding three-solver changes were all positive on average. Per-image Spearman correlations at .05 were .11 for DPIR, −.27 for CM4IR and .06 for PnP-CM. The predictor fails as a reliable ranking model. It uses clean data only for diagnostic evaluation.


### Does the discrepancy survive separate tuning?

We rebuilt three additional kernels with no spectral truncation. For each kernel and layout separately, we chose a four-call DPIR noise multiplier from {.7, 1, 1.5, 2} on four Kodak images. Both layouts independently selected 1 for Gaussian 5 and .7 for the other two. The locked readout (`RESULTS/landscape/transfer.json`) uses the other 12 Kodak images at σ=.05 and a new draw. This is a test of a specific scalar search. The CM schedules were not exhaustively retuned.

| Kernel | Default ΔPSNR | Separately tuned ΔPSNR [95%] | Tuned ΔLPIPS [95%] |
|---|---:|---:|---:|
| Gaussian 5×5, width 1 | +2.286 | +2.286 [2.068,2.545] | −.0752 [−.0903,−.0617] |
| Uniform 9×9 | +1.620 | +1.548 [1.309,1.823] | −.0688 [−.0806,−.0574] |
| Gaussian 13×13, width 2 | +2.313 | +2.217 [1.837,2.660] | −.1107 [−.1205,−.1013] |

Each kernel produced higher aligned PSNR on all 12 images. The same 12 identities occur in every row. The independent convolution discrepancies for aligned operators were below 8 × 10⁻⁷. These are constructed interventions that isolate coefficient assignment. They do not establish that any particular published experiment used these extra kernels. This generalization concerns the size of the benchmark effect for DPIR. The cross-solver ranking effect was tested on the five-tap width-10 blur only.

## Candidate 2 · Correlated sensor noise

At σ=.05 replacing half the independent noise variance with row-shared Gaussian offsets reduced physical deblur PSNR by 8.26 dB for CM4IR, 5.45 for PnP-CM and 11.25 for eight-call DPIR. LPIPS rose by .262, .267 and .337 respectively. Corresponding SR losses were .88, .56 and 1.54 dB. Pixel variance alone did not determine difficulty. The row mode has eigenvalue σ²(1−f+df) at width d. High precision on row means under an independence assumption can force a prior to restore sensor stripes as content.

Two mechanisms were separated. First, supplying the correct covariance matters. On four Kodak blur images, twenty-call CARD attained 27.309 dB and .307 LPIPS compared with 12.600 and .713 for twenty-call DDRM at roughly 4.2 s each. CARD also gained 1.77 dB on SR. [CARD](https://arxiv.org/abs/2512.05268) directly addresses this case. Our comparison supplies true covariance as an oracle. Second, feeding transformed data into the image initializer can introduce a large brightness error. Using the original observation for initialization and the whitened likelihood afterward raised four-call DPIR by 7.25 dB on blur and 6.95 dB on SR versus a literal whitened initialization. This is an implementation control. It does not compare against a published method that requires the bad initializer.

The covariance-aware four-call DPIR prototype with raw initialization exceeded even the per-image best of five isotropic strengths by 2.369 [2.032,2.731] dB on blur and .534 [.409,.665] on SR. However, real dark frames contain cross-channel and short-range spatial correlations in addition to rows. We calibrated σ=.02321 and row fraction .1761 using four dark frames. On 12 Kodak images blurred and corrupted with different measured dark frames, this prototype lost 1.826 dB [−2.296,−1.405] to simply using 1.5 times the estimated noise. LPIPS worsened by .0153 [−.0022,.0326]. This defeats the strong synthetic claim.

In the separate 12 real indoor capture pairs, at twice the dark-frame scale the calibrated row model reached 27.940 dB and .508 LPIPS versus 27.853 and .536 for an isotropic four-call model. At the unmodified dark scale the changes were +.148 dB and −.0097 LPIPS. These limited denoising results are sensitive to scale, scene repetition, exposure and registration. They do not validate real inverse deblurring. Park the noise direction. A substantially stronger noise model and comparisons to existing sensor-specific techniques would be needed.

## Candidate 3 · Shared loss of fine structure

In the paired error analysis (`RESULTS/landscape/shared.json`), CM4IR and DPIR error cosine was .919 on SR at both levels. At .05, about 74% of CM4IR and 77% of DPIR squared error lay in null or weak modes below .12. On physical blur the corresponding fractions were 49% and 60%. Across SR and physical blur the ground-truth simplex oracle for blending the three outputs gained only .036–.096 dB over the best solver per image.

With the same measurement and two independent internal draws, the ratio of half the squared output difference to the average squared error was .022 for CM4IR and .122 for PnP-CM on SR. On physical blur it was .062 and .171. Averaging two PnP outputs gained .275 dB on SR and .390 dB on blur relative to the PSNR of their mean MSE, at twice the neural cost. This ratio is a two-sample diagnostic. It does not identify all uncertainty or rule out better priors. Reject simple output mixing as the primary problem.

## Scope and recommendation

The audit (`RESULTS/landscape/audit.json`) verifies 340 accepted case records with 1,712 arm records and 9,320 restoration-network calls. Arm records include controls, repeated selected/default settings, and unprocessed sensor inputs. Warmups, failed preflights, LPIPS and CPU probes are excluded. No sample count is inflated by treating arms as independent images. The ledger (`EXPERIMENT_LEDGER.jsonl`) stores source and case hashes.

**Develop candidate 1 as a reproducibility and benchmark research problem.** The most defensible result is an algorithm-dependent change in comparative scores under an identical singular spectrum. The CPU prototype and the controlled suite make the finding testable across repositories. The study does not establish priority, a universally better solver or the exact provenance of published tables. The repositories share ancestry, the precision-matched comparison has 12 images, and only the DPIR scalar search was replicated across additional kernel families. The risk predictor failed to explain individual rankings. A top-tier submission would need independent operator families and implementations, a broader set of re-tuned solvers and evidence that the diagnosis changes decisions in independently reproduced benchmarks. No manuscript or external disclosure has been made.
