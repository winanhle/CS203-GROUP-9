# When does measurement noise reach the final reconstruction?

Controlled perturbations in four-step CM4IR and PnP-CM

SC203 Group 9    •    University of Science, VNU-HCM    •    Working paper

**Abstract.** When a solver reuses a noisy observation, which update matters most? We perturb one use of the observation in two four-call restorers. At σ = 0.050 the contrast between opposite and aligned perturbations grew from call 2 to call 4 in CM4IR and shrank in PnP-CM. The difference in those changes averaged 1.355 dB across nine development images and two tasks. A control matching effective noise still left a 0.156 dB gap. Small probes predicted the direction of larger changes more reliably than their magnitude. These findings describe specific solver schedules under simulated noise.

### 1    A change of sign inside the last prediction

Suppose a camera overestimates the brightness of a patch. A correction can make the next network input closer to the true image. Will that correction also improve the reconstruction? We first revisit an archived experiment in which the answer can be checked directly.

In CM4IR [1], a correction from the preceding prediction enters the fourth call alongside fresh noise. In the archived experiment the first three predictions, observation and fresh draw stayed fixed. We removed only the component of that correction in the row space of bicubic downsampling. For the same 16 Oxford cats, a higher error at the fourth input accompanied a lower final error on every image at both σ = 0.032 and 0.035.

[Mean error change before and after the fourth prediction](oxford.pdf)

Figure 1. Removing measured feedback in Cat-256 L2 super-resolution. Both panels show the change in mean squared error (MSE × 10⁶) on distinct vertical scales. Negative means improvement. The tinted interval separates two linearly interpolated crossings. Seven of ten measurement-noise levels are shown.

The mean input error changed sign at σ = 0.02844. The final MSE crossed zero at 0.03937. The difference was 0.01093 (paired image bootstrap 95% interval 0.01038 to 0.01160). The earlier report gave 0.03900 for the crossing of mean PSNR. Averaging a logarithm and taking the logarithm of an average yield different estimands.

These observations motivate a second experiment. We change a single use of the observation and follow that change through the remaining predictions. This intervention also applies to a solver with no direct analogue of the CM4IR feedback vector.

## 2    From measurement to reconstruction

Write y = Ax + e for the observation of an image x. In this section all errors use unit intensity. Let F denote the reconstruction with its random draws held fixed. The notation Fⱼ(y, δ) means that only the measurement update feeding prediction j sees y + δ. Every later update sees the original y. Downstream states are free to respond. Perturbing the physical observation everywhere would answer a different question.

### 2.1    The first affected network input

Before the selected update, both trajectories agree. Consequently the input displacement has an exact linear form for each solver. For a right singular vector with singular value s, the coefficient multiplying the corresponding left-singular component of δ is

> CM4IR factor = g s / (s² + β)        •        PnP-CM factor = s / (s² + λⱼ).

CM4IR adds the backprojection g B(y − Aa) to prediction a, with B the regularized inverse. The offset β is zero on the nonzero super-resolution modes. With blur it equals the signed measurement variance times the task coefficient. The inherited and fresh terms are unchanged at this update. PnP-CM [2] solves a quadratic data step with penalty λⱼ, then updates both the primal and dual variables. Subtracting its two normal equations gives the second expression. We propagate both perturbed variables.

A fixed observation-space dose therefore need not produce a fixed neural input displacement. In particular, increasing λⱼ weakens the immediate PnP-CM response. Any difference between solvers can include this known schedule effect. The experiment measures the whole response and records the first displacement separately.

### 2.2    Why displacement alone cannot establish improvement

Let b be the unperturbed output error, h the change in output and n the number of RGB entries. Expansion of the squared norm gives the exact change in risk

> ΔMSE = 2 (b · h) / n + ‖h‖² / n.

The first term can be negative. The second cannot. For opposite perturbations, let h₊ and h₋ be their output displacements, o = (h₊ − h₋)/2 and v = (h₊ + h₋)/2. Direct subtraction gives

> MSE₊ − MSE₋ = 4 (b + v) · o / n.

If the response is locally affine, v vanishes and only alignment with the existing error determines the sign. At finite dose the even response can alter it. Neither identity predicts a new outcome by itself. Section 5 tests an extrapolation that sees a smaller dose only.

### 2.3    What the measurement can see

For super-resolution we use P = A†A and Q = I − P. Orthogonality splits each term above into row and null contributions. A row-space input change can move the output in both subspaces. The verified blur has full rank. Its small singular values correspond to weakly measured directions and its null space is trivial.

This distinction matters even when the perturbation is easy to measure. For two candidate corrections with the same initial energy, the risk ordering depends on how the remaining network calls transform them and where the transformed directions point relative to the existing error.

## 3    A paired test across two solvers

The earlier experiment used 240 observations of 16 Oxford cats at ten noise levels. We averaged captures within image and level before interpolating the mean zero crossings. The original feedback study motivated a prospective test on a separate, previously studied development panel. We froze the scoring rules and inference code locally before intervention scoring. The crossing analysis is retrospective.

### 3.1    Images, operators and schedules

| Domain | Tune ID | Scored IDs | Shared weights |
| --- | --- | --- | --- |
| LSUN Bedroom | 14 | 49, 97, 158 | Bedroom LPIPS |
| Kodak | 1 | 4, 8, 13 | Bedroom LPIPS |
| CelebA-HQ | 11 | 19, 32, 43 | Face EMA 1175000 |

Table 1. IDs are local manifest indices. In each row the first scored ID receives a second independent draw at σ = 0.050. The two solvers use identical crops, observations, checkpoints and random fields within each comparison.

We use 256 × 256 RGB center crops and simulated white Gaussian noise with σ = 0.025 or 0.050. Signed network inputs use twice these scales. The operators are separable Keys bicubic ×4 with edge-inclusive reflection and zero-padded Gaussian blur with width parameter 10 truncated to five taps per axis. The latter is nearly a box filter. We align the RGB singular values and retain every mode.

A spatial reference on a random tensor and four impulses gave maximum relative action errors of 2.21 × 10⁻⁵ or less for bicubic and 6.67 × 10⁻⁷ or less for blur. Normalized adjoint errors were below 5.6 × 10⁻⁹. The ranks were 12,288 and 196,608. Unperturbed outputs matched both reference implementations in all 24 tuning checks.

Each cell selects the highest mean PSNR on three tuning images. CM4IR uses gains {1, 0.8, 1.2}. PnP-CM scales its penalty sequence by {1, 0.5, 2}. The selected gains were 1 except for CM4IR on high-noise blur (0.8) and PnP-CM on both low-noise tasks (0.5). These limited searches leave schedule choices as a possible explanation.

### 3.2    Six directions at three doses

At call 2 or 4, set the perturbation RMS to 0.05σ, 0.25σ or 0.50σ. Test the realized noise direction, its negative, a Gaussian orthogonal to it, an independent Gaussian, and the direction from y toward the measurement of the preceding prediction. The sixth direction controls for the noise alignment of this last residual.

Specifically let u and r be the unit noise and residual vectors. Set c = r · u and replace r by c u + √(1 − c²) q, with q a random unit vector orthogonal to u. The two perturbations have equal length and give equal ‖e + δ‖. They can still have different spatial spectra and different displacements after backprojection.

Realized noise and clean targets are privileged simulator information. Only the independent random direction and the residual can be constructed without the realized noise vector. The dose still assumes a known noise scale.

### 3.3    Checks against numerical drift

We use single-image calls with matched half-precision convolutions. All 48 zero-dose replays reproduced the anchor exactly. For each nonzero branch the recorded signed interaction plus displacement energy recovered the measured MSE change with maximum absolute error below 8 × 10⁻¹².

## 4    Does timing change the sign contrast?

Define D as the PSNR after an impulse opposite to the realized noise minus PSNR after the same dose along it. Define T as D at call 4 minus D at call 2. Our primary endpoint I subtracts the PnP-CM value of T from the CM4IR value, then averages the two operators within image. A positive I means a larger relative shift toward the last call for CM4IR. It does not rank reconstruction quality.

We prespecified σ = 0.050 and dose 0.25 for this comparison. To count as material, mean I had to reach 0.10 dB, the lower 95% limit had to exceed zero, and both operator means had to be positive. We averaged repeats before taking 20,000 paired bootstrap samples, drawing three images with replacement from each of three domains. All intervals condition on those domains and the selected schedules.

[Early and late PSNR contrasts by solver and task](timing.pdf)

Figure 2. Points show image means of D with 95% intervals. Each contrast uses the same prefix and internal noise. The connecting lines display the timing difference between the two tested calls.

| Task / solver | Call 2, D | Call 4, D | Change, T |
| --- | --- | --- | --- |
| SR ×4 / CM4IR | +0.284 [+0.195, +0.403] | +1.278 [+0.710, +2.153] | +0.994 [+0.508, +1.749] |
| SR ×4 / PnP-CM | +0.177 [+0.107, +0.287] | +0.009 [+0.006, +0.012] | −0.168 [−0.274, −0.100] |
| Blur / CM4IR | +0.531 [+0.114, +1.031] | +1.727 [+0.967, +2.624] | +1.196 [+0.778, +1.628] |
| Blur / PnP-CM | +0.396 [+0.267, +0.557] | +0.045 [+0.031, +0.061] | −0.351 [−0.495, −0.235] |

Table 2. Paired differences in dB, with two-sided 95% intervals. Only the interaction averaged over both operators is primary. The individual cells and secondary outcomes are descriptive.

**Primary finding.** Mean I was +1.355 [+0.817, +2.024] dB. It was +1.162 [+0.610, +2.031] dB for bicubic and +1.547 [+1.014, +2.114] dB for blur. The joint development criterion was met. The combined interaction was positive for 9 of nine images. Omitting any one image gave means between 1.042 and 1.471 dB.

### Secondary prediction

We expected D to exceed 0.05 dB at call 4 for CM4IR and call 2 for PnP-CM. All four operator-specific means cleared this descriptive threshold. For PnP-CM at call 4, D was just 0.009 dB on bicubic and 0.045 dB on blur. These small endpoint contrasts motivate checking the displacement produced by the data step before interpreting the difference as a property of the denoiser.

## 4.1    Individual images and dose sensitivity

[Per-image difference of timing contrasts at the primary setting](images.pdf)

Figure 3. Each vertical segment joins two operator-specific interactions for the same local ID. All nine images are included. Within each domain the labels correspond to the manifest in Table 1.

| Noise σ | Dose | SR ×4 | Blur | Mean I [95% interval] | I > 0 |
| --- | --- | --- | --- | --- | --- |
| 0.025 | 0.05 | +0.064 | +0.330 | +0.197 [+0.121, +0.288] | 9/9 |
| 0.025 | 0.25 | +0.460 | +2.380 | +1.420 [+0.843, +2.126] | 9/9 |
| 0.025 | 0.50 | +1.275 | +4.927 | +3.101 [+2.116, +4.290] | 9/9 |
| 0.050 | 0.05 | +0.120 | +0.171 | +0.145 [+0.104, +0.195] | 9/9 |
| 0.050 | 0.25 | +1.162 | +1.547 | +1.355 [+0.817, +2.024] | 9/9 |
| 0.050 | 0.50 | +2.565 | +4.671 | +3.618 [+2.531, +4.852] | 9/9 |

Table 3. Timing interactions in dB at all six noise and dose combinations. Dose is measured in multiples of σ. The same images recur across cells. The intervals are unadjusted.

### A large sign contrast need not imply a large gain

The largest contribution came from Kodak 4. Excluding it reduced the primary mean from 1.355 to 1.042 dB. Differences remained positive on each operator for each image at the primary setting. Independently computing the contrasts from MSE gave a maximum discrepancy below 0.000004 dB per image. Enumerating the 19,683 ordered stratified resamples gave a 95% interval of 0.817 to 2.017 dB.

Consider CM4IR under blur at call 4. Against the unperturbed output, moving opposite to the noise gained only 0.054 dB. Moving along the noise lost 1.673 dB. The resulting 1.727 dB difference measures sensitivity to sign. It would substantially overstate the benefit attainable by removing the error. At call 2 both directions hurt, by 0.136 and 0.667 dB respectively.

Pixel and feature distances can also disagree. In bicubic CM4IR at call 2 the opposite impulse gained 0.284 dB over the aligned impulse, yet VGG LPIPS increased by 0.0147. Reporting only the pixel contrast would hide that cost.

### Do the tested doses cover the same input changes?

We checked the range of first-input RMS displacements across the three doses separately for each sign and observation. On bicubic PnP-CM at σ = 0.050, even the largest late displacement reached only 68.6–68.8% of the smallest early one in all 24 sign and observation pairs. At σ = 0.025 the ratio was 78.5–78.7%. Matching those displacements requires new doses. The other three task and solver combinations had overlapping ranges, which alone cannot ensure equal direction or spectrum.

## 5    Which explanations survive?

### 5.1    How much signal reaches the network?

We split the response into two factors. The first divides the RMS change in the first affected input by the RMS of the measurement impulse. The second divides the RMS change in the final output by the first input change. A value below one for the latter means contraction in RMS. It says nothing by itself about whether reconstruction error improves.

| Task / solver | Lift 2 | Lift 4 | Gain 2 | Gain 4 | Null 2 | Null 4 |
| --- | --- | --- | --- | --- | --- | --- |
| SR ×4 / CM4IR | 1.301 | 1.301 | 0.377 | 0.833 | 38.7% | 15.9% |
| SR ×4 / PnP-CM | 0.183 | 0.013 | 1.191 | 0.886 | 21.6% | 10.3% |
| Blur / CM4IR | 2.585 | 2.585 | 0.478 | 0.602 | — | — |
| Blur / PnP-CM | 0.258 | 0.029 | 1.005 | 0.884 | — | — |

Table 4. Exploratory ratios averaged over the two signed directions at the primary setting. Lift measures the first displacement. Gain measures subsequent transport. Null denotes the fraction of final displacement energy invisible to the forward operator. The full-rank blur has no such subspace.

On bicubic inputs, the immediate CM4IR displacement is the same at both calls, but the output retained 38% of its RMS at call 2 and 83% at call 4. For PnP-CM the initial displacement itself fell by a factor of about 15. Thus the PnP-CM pattern is partly explained by the data step. It cannot be attributed solely to the learned prior.

### 5.2    Matched noise still leaves a gap

At the primary setting, subtracting the matched control from the residual direction gave −0.156 [−0.182, −0.131] dB. This met the prespecified −0.05 dB threshold with an upper limit below zero. Effective-noise RMS matched to within 10⁻⁹. The largest mean deficits occurred at call 4 in CM4IR, 0.475 dB for bicubic and 0.503 dB for blur. A scalar noise level cannot fully explain this difference. Frequency content and first-state displacement remain possible causes.

### 5.3    Predicting a finite intervention from one small probe

For each direction let h be the output displacement at dose 0.05. Extrapolate the displacement by a factor of ten for dose 0.50. For the squared error, the linear term L then equals 20 (b · h)/n and the energy term E equals 100 ‖h‖²/n. All four forecasts use the same anchor. No target-dose displacement enters the forecast.

| Forecast | Absolute error | 95% interval | Sign score |
| --- | --- | --- | --- |
| Zero change | 171.78 | [162.13, 187.83] | 50.0% |
| Energy E | 451.09 | [319.66, 573.70] | 61.3% |
| Signed term L | 180.40 | [158.55, 203.32] | 79.1% |
| L + E | 373.27 | [251.63, 481.89] | 86.6% |

Table 5. Mean absolute forecast errors in MSE × 10⁶ across 1,008 paired rays, weighted equally by image after repeat averaging. Sign agreement assigns half credit for ties. The clean target makes L an oracle diagnostic.

The joint forecast missed the requirement to lower absolute error by at least 10% against every alternative with all paired upper limits below zero. The difference against L alone was +192.86 [+88.33, +291.22] in the units of Table 5.

## 6    Does the input favor too much feedback?

The impulse experiment perturbs one use of y. A separate test returns to the original CM4IR feedback vector. Write u(r) = u(0) + r Pv for the last neural input, with P the row projector, v the inherited feedback and r the retained fraction. Hold the initial trajectory, measurement correction, unmeasured feedback and fresh draw fixed. On the grid {0, 0.25, 0.50, 0.75, 1}, let rᵢ minimize input MSE and rₒ minimize final MSE. Both choices require the clean image.

### 6.1    The pattern in prior scores

Among 330 archived captures we found 281 with rᵢ > rₒ, 49 ties and no case with rᵢ < rₒ. This ordering was discovered after scoring. Several captures share the same noise-free image. On Oxford, the input-based choice lost 0.096 dB on average against the output-based choice, even though it gained 0.144 dB over leaving feedback unchanged. We weight noise levels equally within image.

| Historical panel | Images | Captures | Higher | Equal | Lower |
| --- | --- | --- | --- | --- | --- |
| Oxford / bicubic | 16 | 240 | 205 | 35 | 0 |
| Oxford / box | 6 | 30 | 28 | 2 | 0 |
| Oxford / alternate weights | 6 | 30 | 24 | 6 | 0 |
| Places / Bedroom weights | 6 | 30 | 24 | 6 | 0 |

Table 6. Higher and lower compare the retention preferred by input error with the retention preferred by final error. The six Oxford images used for box and alternate weights are the same subset of the first row.

### 6.2    A new attempt to falsify the ordering

We locked a follow-up after the impulse study started, before computing the new retention curves. We reused its nine development images, the same observations and the selected CM4IR gains. We predicted no negative gap G = rᵢ − rₒ. A weaker prediction required mean G of at least 0.10 with a positive lower 95% limit. For full-rank blur this is a stress test of the entire feedback vector.

| Operator | Higher | Equal | Lower | ≥0.01 dB | Mean G [95% interval] | Loss (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| Bicubic ×4 | 18 | 3 | 0 | 0 | +0.361 [+0.306, +0.417] | 0.079 |
| Blur | 17 | 3 | 1 | 1 | +0.292 [+0.208, +0.361] | 0.417 |

Table 7. Of 21 captures per operator, the fourth count identifies reversals costing at least 0.01 dB. Loss is the PSNR regret of the input choice averaged across all cases with equal weight per noise level and image. Smaller retention wins an exact tie.

The mean gap passed the weaker criterion for both tasks. On Kodak 4 under blur at σ = 0.025, the input preferred half retention and the output preferred full retention. The difference cost 0.650 dB. This counterexample rules out extending the strict ordering to full-rank blur. No reversal appeared in the 21 super-resolution captures. That finite panel cannot establish a universal law.

| Retention | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
| --- | --- | --- | --- | --- | --- |
| Input MSE × 10⁶ | 9,311.7 | 7,439.8 | 6,525.0 | 6,567.3 | 7,566.7 |
| Final PSNR (dB) | 32.109 | 32.645 | 32.749 | 32.953 | 33.399 |

Table 8. Kodak 4 under blur. The smallest input error and highest final PSNR occur in different columns.

## 7    Scope and next test

The most consistent finding is the separation between immediate and downstream effects. In the earlier Oxford grid the input and output error changes disagreed in 60 of 160 image-level pairs. Only one pair changed sign when moving from the measured output to the whole output. Much of the reversal already occurred within measured coordinates. This count is descriptive because each image contributes ten levels.

### Relation to prior work

Consistency models support few-step prediction [3]. CM4IR already carries a signed noise estimate between calls [1]. PnP-CM uses a different sequence of data and prior updates [2]. DDRM and DDNM treat singular or null directions explicitly [4, 5]. FIRE models colored error [6], while NFCDS controls noise by frequency [7]. We ask how a signed, one-use change propagates under a fixed solver trajectory. The experiments do not establish priority for subspace processing or a new restoration algorithm.

### What a stronger test must separate

First repeat the comparison at equal RMS displacement of the first affected state. Match energy within singular-value bands and test additional penalty schedules. If the timing contrast vanishes, narrow the conclusion to differences in data-step scaling. If it persists, freeze the remaining hypothesis on development data before testing new identities. Do not infer a deployable rule from an oracle contrast.

### Reproducibility and limits

The main panel used 84 solver cases and 3,024 perturbed reconstructions. A complete trajectory has four neural evaluations. Prefix reuse and 48 zero checks gave 6,480 evaluations. The retention test added 336. Case execution took 23.6 minutes on a laptop RTX 4050 including scoring, excluding setup and tuning. We recorded RGB PSNR, SSIM, VGG LPIPS [8] and clean measurement RMSE. No human preferences were collected.

The accompanying package contains code, local locks, raw scalar traces, forecast errors and per-image results. No new independent cohort was opened. Pretraining overlap is unknown. Kodak uses a Bedroom prior. The synthetic noise, small strata and constrained schedule search limit external validity.

### References

1. [T. Garber and T. Tirer. Zero-Shot Image Restoration Using Few-Step Guidance of Consistency Models (and Beyond). CVPR, 2025.](https://arxiv.org/abs/2412.20596)

2. [M. Gülle, J. Yun, Y. U. Alçalar and M. Akçakaya. PnP-CM: Consistency Models as Plug-and-Play Priors for Inverse Problems. 2026 revision.](https://arxiv.org/abs/2509.22736)

3. [Y. Song, P. Dhariwal, M. Chen and I. Sutskever. Consistency Models. ICML, 2023.](https://arxiv.org/abs/2303.01469)

4. [B. Kawar, M. Elad, S. Ermon and J. Song. Denoising Diffusion Restoration Models. NeurIPS, 2022.](https://arxiv.org/abs/2201.11793)

5. [Y. Wang, J. Yu and J. Zhang. Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model. ICLR, 2023.](https://arxiv.org/abs/2212.00490)

6. [M. C. Bendel, S. K. Shastri, R. Ahmad and P. Schniter. Solving Inverse Problems using Diffusion with Iterative Colored Renoising. 2025.](https://arxiv.org/abs/2501.17468)

7. [Z. Wang, H. Liu, J. Li and Z. Wei. NFCDS: A Plug-and-Play Noise Frequency-Controlled Diffusion Sampling Strategy for Image Restoration. 2026.](https://arxiv.org/abs/2601.21248)

8. [R. Zhang et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR, 2018.](https://arxiv.org/abs/1801.03924)
