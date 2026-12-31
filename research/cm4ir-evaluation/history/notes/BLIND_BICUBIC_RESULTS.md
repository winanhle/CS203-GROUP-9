# Bicubic AFHQ rerun with hidden Gaussian noise scale

On 300 matched AFHQ reruns, blind CM4IR certified 41/300 edits. Its changes against unsplit blind BlockJS were -0.02505 dB PSNR and -0.000077 LPIPS. At least one frozen PSNR or LPIPS margin was not met.

The blind pipeline estimated the auxiliary noise scale from the LR DCT corner and bounded the unknown scale using the same corner energy. It used a projected directional contrast outside the corner and a simultaneous noise bound on any achieved edit inside the corner. The error budgets were 1% for the noise scale, 1% for the corner noise, and 3% for the directional term.

| Restorer | Profile | Blind group | Plug-in | Known validator | Profile harms | Useful refusals |
|---|---:|---:|---:|---:|---:|---:|
| CM4IR | 41 | 11 | 70 | 210 | 0 | 203 |
| PnP-CM | 300 | 290 | 300 | 300 | 0 | 0 |

| Restorer | Comparator | ΔPSNR in dB | ΔLPIPS |
|---|---|---:|---:|
| CM4IR | Blind unsplit BlockJS | -0.02505 [-0.02854, -0.02188] | -0.000077 [-0.000286, +0.000138] |
| CM4IR | Blind split BlockJS | -0.01456 [-0.01757, -0.01183] | +0.000640 [+0.000481, +0.000800] |
| CM4IR | Blind split group | +0.00548 [+0.00277, +0.00865] | -0.000106 [-0.000176, -0.000046] |
| CM4IR | Known unsplit BlockJS | -0.03714 [-0.04075, -0.03387] | +0.000712 [+0.000473, +0.000952] |
| PnP-CM | Blind unsplit BlockJS | -0.00917 [-0.01018, -0.00816] | +0.000069 [-0.000088, +0.000228] |
| PnP-CM | Blind split BlockJS | +0.00000 [+0.00000, +0.00000] | +0.000000 [+0.000000, +0.000000] |
| PnP-CM | Blind split group | +0.00211 [+0.00068, +0.00395] | -0.000050 [-0.000097, -0.000014] |
| PnP-CM | Known unsplit BlockJS | -0.01212 [-0.01319, -0.01104] | +0.000287 [+0.000128, +0.000446] |

CM4IR profile coverage gain versus the blind group gate was +10.0 [+6.0, +14.3] percentage points. Median point and upper estimates were 0.03247 and 0.03466, respectively. The upper estimate missed the benchmark scale on 0/300 images. At the matched edit mask, CM4IR changed by -0.00853 [-0.00975, -0.00735] dB PSNR and -0.000825 [-0.000971, -0.000678] LPIPS. Intervals are paired 97.5% intervals.

On CM4IR, switching between the ungated inputs changed PSNR by -0.01049 dB. Applying the profile on the split proposal changed it by a further -0.01456 dB. The profile accepted 0 harmful edits, while blind ungated split BlockJS increased clean LR loss on 44 images. The profile withheld 203 edits that would have reduced clean LR loss.

The post-hoc multiregion upper bound certified 69/300 CM4IR proposals with no new neural calls. Against blind unsplit BlockJS its change was -0.02179 [-0.02491, -0.01897] dB and -0.000176 [-0.000381, +0.000032] LPIPS.

In the flat-corner synthetic null, profile and plug-in falsely accepted 79 and 3765 of 30,000 harmful edits.

Frozen protocol (`blind_bicubic_lock.json`) · [Per-image scores](../index.csv) (`runs/afhq_blind_scores/per_image.csv`) · Summary (`runs/afhq_blind_scores/summary.json`) · Stress test (`runs/afhq_blind_scores/stress.json`) · Power diagnostics (`runs/afhq_blind_scores/power_diagnostics.json`)
