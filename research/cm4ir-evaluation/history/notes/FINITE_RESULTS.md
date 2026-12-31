# Learning a correction before the fourth restoration call

**Decision on the locked primary experiment.** Preserve the confirmed feedback model. None of the four trained policies earned independent confirmation. The direct CNN learned an effective correction relative to its matched input-loss control, yet failed to beat the existing output calibration on Oxford bicubic ×4 at σ = .05. Its benefit varied across forward operators and noise levels. All evidence here is development evidence.

Protocol (`FINITE_PROTOCOL.md`) · Mathematics, architectures and prior work (`FINITE_THEORY.md`) · Replay and artifacts (`FINITE_REPLAY.md`) · Research history (`RESEARCH_STATE.md`)

## Design and limits

Train on 208 AFHQ cat images and validate on 24 other AFHQ images. Evaluate on 32 Oxford cat images for bicubic, 12 separate Oxford cats for box and 12 Places bedrooms for checkpoint and scene transfer. Selection used deterministic hash order, file SHA exclusion and a 63-bit perceptual fingerprint within these 288 images. Image separation does not establish that different photos never depict the same animal. No COCO images enter this study. The 130 historical cases retain their prior status and the 128-image reserve stays sealed.

Every image is 256² with a 64² observation. Training cycles σ through .05, .038, .05, .025, .05, .045, .05, .055 and uses a box kernel on every fifth image (41/208). Each training identity gets one sampled noise condition. AFHQ validation uses 16 high and 8 transition cases, all bicubic. Oxford uses the cat L2 checkpoint. The bedroom LPIPS checkpoint changes simultaneously with the scene distribution. Box evaluation tests new images with a seen operator. Independent sampler and measurement seeds are paired across methods. The primary 32 images have 40 captures, with the first eight repeated under a second measurement draw. Bootstrap intervals resample images 20,000 times after averaging repeats. These are individual percentile intervals with fixed trained weights. They exclude training-seed variability and have no multiplicity adjustment.

Each arm gets three common evaluations followed by one final denoising prediction. A selects one of five actions, B predicts an additive 64² RGB field, C mixes actions spatially in measured coordinates, D predicts a direction distilled from gradients and uses fixed RMS. The matched input twin of B minimizes aggregate pre-denoising error. Both twins use width 24, 9,195 parameters, identical initialization, Adam at .002 and one update per image. Prediction uses observation, measured history, estimated scale, retention and operator only. Offline clean supervision and oracle branches have separate costs. The calibrated comparator applies its high branch only at estimated σ ≥ .045, otherwise using the frozen action. The raw summary's calibrated entry is the ungated branch included in the action menu. Use controls (`runs/finite/controls.json`) for the deployed comparator.

## Primary comparison

Oxford bicubic ×4 at .05. Clean LR MSE measures error to the clean forward image in [0,1] units, scaled by 10⁶. Lower LPIPS and LR error are better.

| Four-call arm | PSNR dB | LPIPS | SSIM | Clean LR MSE ×10⁶ |
|---|---:|---:|---:|---:|
| Original CM4IR | 27.5587 | .37430 | .73750 | 374.7 |
| Frozen feedback | 27.5587 | .37430 | .73750 | 374.7 |
| Tuned guidance | 27.5675 | .37797 | .73833 | 377.4 |
| Output calibration | 27.6082 | .37019 | .74055 | 359.0 |
| PnP-CM | 25.8978 | .41402 | .68526 | 890.8 |
| A global risk | 27.6068 | .37049 | .74051 | 359.5 |
| B downstream CNN | 27.6042 | .37040 | .74295 | 357.9 |
| Input-loss twin | 27.4630 | .39143 | .73584 | 408.1 |
| C local risk | 27.5965 | .37135 | .73976 | 362.6 |
| D distilled direction | 27.5917 | .37393 | .74070 | 363.7 |

PnP-CM is the pinned implementation on shared measurements with the common prior and fixed configuration. This is a reference comparison without a new PnP-specific search. Tuning and training costs differ across families. B minus the input twin was +.1412 [.1186,.1647] dB, versus tuned +.0368 [.0124,.0692], versus frozen +.0456 [.0211,.0808], and versus output calibration −.0040 [−.0165,.0146]. Its LPIPS change against calibration was +.00021. The median PSNR change was −.0087 with 5/32 wins. Image 0231 gained .232 dB, 0118 lost .053 dB and removing the best case gives −.0116 dB. Exploratory rank correlations with LR gradient strength, chroma and estimated noise were −.214, −.305 and +.153. These are weak grounds for choosing individual cases. Per-image evidence (`runs/finite/heterogeneity.json`)

At .05 on Places B lost .0108 [−.0150,−.0065] dB with 2/12 wins and +.00138 LPIPS. On Oxford box it gained .1301 [.1021,.1651] dB on 12/12, improved LPIPS by .01940 [.01208,.02716], increased SSIM by .0117 and reduced clean LR error by 56.5 ×10⁻⁶. A and C gained .0862 and .1099 dB respectively on box. The extra operator control below tests whether the old calibration was too weak here.

## What scaling changed

Mean decoded PSNR improvement over frozen feedback, dB. The train probe comprises the same eight in-sample identities throughout. All 208 training identities contributed to the final fit. Training examples are nested. A and C hold update counts fixed, B grows the number of updates, D learns changing gradient labels.

| Model | Train probe 32 / 128 / 208 | Validation 32 / 128 / 208 |
|---|---|---|
| A | .0511 / .0511 / .0502 | .0207 / .0246 / .0279 |
| B | .0263 / .0464 / .0553 | .0069 / .0148 / .0158 |
| C | .0613 / .0518 / .0537 | .0182 / .0203 / .0220 |
| D | .0348 / .0274 / .0300 | .0122 / .0070 / .0095 |
| Input twin | −.0892 / −.1513 / −.1264 | −.0840 / −.1446 / −.1338 |

At exactly 128 updates, B trained on 128 unique samples minus four passes over 32 scored −.0013 [−.0048,.0025] dB on validation. This single order and seed do not establish a benefit from more identities. The input loss improved in its own domain while decoded validation performance declined. There is little justification for scaling this precise setup to thousands.

## Mechanism and falsification

1. **Menu saturation.** On 83 high-noise bicubic training cases calibration won 77. An oracle choosing among all five gained only .00033 dB beyond it. Calibration tied or beat every menu alternative on all 40 primary captures. Spatial clean tile selection followed by re-decoding gained .0164 dB. This is one spatial construction, not a bound on all fields. AFHQ validation gave .0316 dB for the global oracle, .0255 for a blind scale and operator nearest-neighbor selector and .0279 for A against frozen. Width 8 gave .0235 for A and .0188 for C at 208.
2. **Direction versus size.** On 12 validation cases, at RMS .020 the clean HR gradient yielded +.6184 dB, a clean gradient lifted through the CNN's bilinear parameterization +.5055 [.394,.631], projected menu gradient −.0117, B rescaled −.1165 and D −.0841. At .008 the lifted gradient still gave +.2259 while B gave +.0123. B at its own dose gave +.0146. The clean directions are privileged diagnostics. The lifted test shares B's linear output space but need not satisfy its pixelwise tanh cap or be realizable by shared network weights.
3. **Predictability.** The menu captured 1.69% of training gradient energy on average. The first eight uncentered components of normalized LR gradients captured 7.02%, with 175 needed for 90%. This rules out strong concentration in these unregistered coordinates only. D's held gradient cosine was .1205 versus .0677 with measured history removed. Width 24 to 48 raised training cosine .1347 to .1556 and lowered validation .1205 to .1111. The direction target shifts between training at B's current input and testing at the frozen input. Generalization, target shift and representation remain confounded.
4. **Stage.** Reducing measured carry by .25 before call three changed PSNR by −.0066 [−.0226,.0088] versus +.0289 [−.0016,.0627] before call four. Increasing it by .25 gave −.0380 and −.0704. These are native-anchor perturbations. The reduction effects alone do not establish a stage ordering.

*Figure omitted from the public export. Learning curves, primary failures and lower-noise comparisons*

## Why better risk prediction was insufficient

On the same 24 AFHQ validation states the first-order loss derivative chose the best action 5/24 times and cost .1481 dB relative to frozen. Linearizing the denoiser and retaining the squared response chose 24/24 and gained .0316 dB at both finite difference scales. Both diagnostics use the clean target. A chose 19/24 and gained .0279 dB. The added squared response alone reverses the derivative result. This experiment provides no evidence that nonlinear response modeling is necessary to rank these five actions.

Mean absolute error in relative MSE percentage points was 1.609 for the scale and operator selector, .822 for A and .851 for the privileged linearized denoiser at step .025. A improved over the scale baseline by .787 [.313,1.260] points but only .0024 dB in action value. Removing the extra backprojection action reduced the slope-only loss to a gain of .0265 dB and gave MAEs of .528, .382 and .131 respectively. A single risky action thus explains much of the apparent prediction advantage. Derivation (`FINITE_THEORY.md`) · Finite response (`runs/finite/response.json`) · Action ablation (`runs/finite/contrast.json`)

## Lower noise and matched kernel experiments

The 208-image weights stayed fixed. The first eight Oxford scenes were scheduled for lower noise. The further 24 received these two noise conditions after seeing the initial scores. Both groups belong to the original 32. The pooled results are descriptive.

| B minus deployed calibration | First 8 dB | Further 24 dB with 95% interval | Further 24 wins | Pooled dB | Pooled ΔLPIPS |
|---|---:|---:|---:|---:|---:|
| σ .025 | +.0926 | +.0348 [.0272,.0437] | 24/24 | +.0493 | −.00342 |
| σ .038 | +.0904 | +.0341 [.0216,.0494] | 23/24 | +.0482 | −.00473 |

The sign replicated more consistently than the size. At .038 the loss was on 0234 (−.0347 dB). The first eight include 0231, which gained .317 and .279 dB at the two lower levels and .235 and .229 dB over two high-noise draws. Conversely 0118 gained .166 and .154 dB at the lower levels and lost .070 and .036 dB at high noise. This is within-image evidence of a regime interaction. C improved .0549 dB at .025 with 32/32 wins and −.00522 LPIPS. Its mean PSNR advantage over B there has an interval crossing zero. At .038 B beat C by .0188 [.0055,.0368] dB. A gave the largest average LPIPS reductions at these levels but also suffered a .159 dB loss on an individual .038 case. Additional cases (`runs/finite/extension.json`) · Pooled paired contrasts (`runs/finite/pooled.json`)

**Kernel crossover.** On the same 12 Oxford box identities, changing the kernel to bicubic while holding scene and Gaussian draws fixed changed B's advantage over the calibrated branch from +.1301 to −.0028 dB. The difference was +.1329 [.0959,.1725] dB. Flipping only the network's operator bit cost .0552 dB on box and .2673 on bicubic. The network uses that bit, although this deliberately inconsistent input can itself be out of distribution.

Only 15.6% of B's box action energy lay parallel to measured feedback. Keeping only this component lost .1665 dB against B. Yet a separately chosen fixed half retention closed most of the gap. B minus half retention was +.0195 [.0044,.0363] dB with −.00665 LPIPS. Against a clean selector over five retention levels (0 to 1 by .25), B scored −.0025 [−.0216,.0179] dB and −.00437 LPIPS. The selector is diagnostic. These results distinguish the geometry of a learned field from the quality of a different, much simpler action. Crossover data (`runs/finite/cross.json`)

**Training-selected extra backprojection.** On all 21 AFHQ box training cases at .05 the extra .20 correction won the original five-way comparison. A follow-up training-only sweep over 0, .1, .2, .3, .4, .5, .6, .8 selected .20 by average PSNR. On the 12 held box images this fixed arm beat calibration by .0898 dB. B versus that arm gained .0404 [−.0062,.0928] dB on 8/12 and reduced LPIPS by .01408 [.00807,.01932]. The LPIPS improvement merits attention even though PSNR superiority is unresolved. Half retention was a separate exploratory control identified on development. Sweep and held results (`runs/finite/bp.json`)

## Cost, audit and decision ledger

The local RTX 4050 used four backbone calls plus one auxiliary prediction per learned reconstruction, with no online gradients. The calibrated reference uses four calls and no learned controller. Six synchronized single-image measurements per policy with rotated ordering gave median times of 780.5 ms calibrated, 781.5 A, 780.1 B, 782.5 C and 781.1 D. The common path constructs the action tensors for all timed methods. This measures the experimental implementation. Sub-millisecond differences are inconclusive. Peak PyTorch allocation was about 1.63 GB for inference. There is no separate timing claim for PnP-CM.

Cache generation took 359.7 s. The paired B and input training trace recorded 370.7 s including reverse passes and CPU activation offload, with peak GPU allocation 1.812 GB. The repeated-data ablation added 167.6 s of training. Risk fits used 8.49 s across 12 CPU fits and direction capacity fits 29.61 s across 12. Oracle gradient and stage probes used 97.5 s. These component times exclude setup and some I/O. The audit (`runs/finite/audit.json`) accounts for 6,716 backbone image forwards and 316 backward passes in the completed design, including follow-ups and timing, excluding preliminary debugging. Maximum single versus batched PSNR discrepancy was .000042 dB. The audit verified development hashes and the historical lock, and recorded 691 artifacts.

| Hypothesis | Decision from these runs |
|---|---|
| More images alone fix B | Unsupported at matched 128 updates. Larger training needs a better signal or action family. |
| A richer risk predictor substantially improves global selection | Rejected for this menu on primary data. Even privileged selection has zero observed margin. |
| Greater spatial freedom suffices | Unsupported. Clean actions work, yet predicted directions fail at the same large dose. |
| Derivative-only failure establishes a need for nonlinear risk learning | Rejected on validation. Squared linearized response recovered every winning action. |
| The information ceiling is fundamental | Unresolved. One seed, finite architectures, moving gradient targets and a narrow menu cannot establish this. |
| The method is ready for an independent benchmark | Rejected. It missed the internal primary gate. Stronger operator-specific controls removed most of the apparent box advantage. |

**Next decisive test.** Hold the training anchor fixed and create paired independent captures per scene and operator. Estimate cross-capture repeatability of the signed clean gradient after removing the training-fitted operator and scale average. Compare prediction of this residual with a matched randomized-history control and evaluate realized finite-step gains against jointly tuned retention and backprojection. A cross-capture signal tests scene-stable structure only. A capture-specific predictable component can still exist. Require replicated gains over that joint control on new development scenes before considering confirmation. No manuscript or independent evaluation is warranted by this cycle. The existing confirmed method is preserved.
