# Independent COCO/Bedroom replication

The external cohort contains 147 COCO val2017 images with a non-crowd bed annotation. All were new to this project’s evaluations. The separately trained OpenAI Bedroom-256 LPIPS consistency checkpoint replaces the Cat checkpoint used for Oxford. Both CM4IR and PnP-CM used 4 neural evaluations, with schedules carried forward unchanged. The forward operator is still 4× nonoverlapping box averaging. The two datasets and checkpoints change jointly in this comparison.

One exact-lift positive-part BlockJS candidate was generated per available image at LR RMSE σ/8 on [0,1]. Thus every gate evaluated the same pixels, the same measured shift and the same amount of change. A gate that abstains returns the original anchor. Complete cohort metrics compare these accept-or-abstain policies. They can differ even though each offered image is identical. The study used **no replacement direction** when BlockJS was degenerate.

## Primary result

On CM4IR at σ=0.025, all 147 BlockJS directions were available. Ordered certified **35/147**, versus **4/147** for group χ, **16/147** for sphere χ, and **12/147** for the previous multiscale rule. The primary coverage criteria passed. The gains were +21.1 percentage points [13.6, 29.3], +12.9 [6.8, 19.7] and +15.6 [8.8, 23.1], respectively. These are the locked 98.33% paired intervals.

| Primary comparison, ordered minus control | ΔPSNR dB | Δ VGG-LPIPS | Quality conclusion |
|---|---:|---:|---|
| Previous multiscale gate | +0.00744 [0.00383, 0.01193] | −0.000166 [−0.000289, −0.000055] | Both metrics improve |
| Ungated fixed BlockJS | −0.02343 [−0.02777, −0.01940] | +0.000230 [−0.000064, +0.000519] | LPIPS meets the +0.001 margin. PSNR misses the −0.02 dB margin. |

Quality brackets use the locked 97.5% paired intervals. These numerical margins are not a psychophysical calibration. None of the 35 accepted edits raised clean-LR MSE. All 23 edits certified only by ordered over the multiscale gate improved PSNR and clean-LR MSE, and 19 improved LPIPS. The ungated proposal improved PSNR and clean-LR MSE on all 112 images withheld by ordered in this cell. The certificate is therefore conservative even on a condition in which it covers substantially more edits.

*Figure omitted from the public export. Identical BlockJS candidates with their certificate bounds and realized losses*

## Secondary conditions

| Model and noise σ | Available / 147 | Group | Sphere | Previous multiscale | Ordered | Harm after ordered | Harm with ungated fixed proposal |
|---|---:|---:|---:|---:|---:|---:|---:|
| CM4IR 0.025 | 147 | 4 | 16 | 12 | 35 | 0 | 0 |
| PnP-CM 0.025 | 147 | 147 | 147 | 147 | 147 | 0 | 0 |
| CM4IR 0.075 | 70 | 0 | 0 | 0 | 0 | 0 | 68 |
| PnP-CM 0.075 | 147 | 64 | 0 | 62 | 80 | 0 | 0 |

At σ=0.075, ordered PnP-CM certified **80 rather than 62** for multiscale. Its policy improved PSNR by **0.02219 dB** [0.01101, 0.03507] and LPIPS by **−0.000206** [−0.000335, −0.000097]. Low-noise PnP-CM reached a ceiling where every gate returned the same candidate. High-noise CM4IR reached a floor. None of the available fixed-drift proposals passed a gate, and 68/70 of them increased measurement error when used ungated. This harm count concerns BlockJS forcibly scaled to the common offered drift, not a claim about its native shrinkage gain.

The audit checked 588 restorations and 2,352 model evaluations. All 3,528 gate outcomes returned exactly the shared candidate or exactly the anchor in the recorded scoring. The largest realized LR drift mismatch was 1.49×10⁻⁹ on [0,1].

## Protocol and evidence

Frozen low-noise lock (`external_blockjs_lock_025.json`) · Frozen high-noise lock (`external_blockjs_lock_075.json`) · COCO test manifest (`external_coco_bed/manifest.json`) · [Low-noise scores](../index.csv) (`runs/external_blockjs025/per_image.csv`) · [High-noise scores](../index.csv) (`runs/external_blockjs075/per_image.csv`) · Replay instructions (`EXTERNAL_REPRODUCE.md`)
