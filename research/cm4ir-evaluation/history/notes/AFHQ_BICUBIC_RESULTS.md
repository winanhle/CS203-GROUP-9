# AFHQ bicubic transfer of the frozen Gaussian directional validator

The test used 300 fresh AFHQ v1 validation cats, the official OpenAI Cat-256 L2 checkpoint, ×4 Keys bicubic downsampling with reflective boundaries, Gaussian σ = 0.025 and 4 neural evaluations per reconstruction. The offered LR RMS drift was 0.003125. The directional validator retained τ = 0.25 and a one-sided 95% bound for a single proposal.

All gates on the split arm evaluated the identical achieved edit after bicubic lifting, pixel clipping and scalar drift matching. Unsplit BlockJS used a separate 4-NFE reconstruction on the unperturbed measurement. An abstention retained the corresponding anchor and contributed zero achieved drift.

## Certification and paired quality

Both locked CM4IR coverage contrasts passed. Both locked quality comparisons met their margins.

| Restorer | Unsplit ordered | Split ordered | Split validator | Clean LR harms from validator |
|---|---:|---:|---:|---:|
| CM4IR | 30 | 29 | 210 | 0 |
| PnP-CM | 300 | 300 | 300 | 0 |

| Restorer | Comparator | Δ coverage (pp) | ΔPSNR (dB) | ΔLPIPS |
|---|---|---:|---:|---:|
| CM4IR | Split ordered | +60.3 [+54.0, +66.7] | +0.01951 [+0.01664, +0.02255] | -0.001022 [-0.001210, -0.000840] |
| CM4IR | Unsplit ordered | +60.0 [+53.7, +66.3] | +0.01435 [+0.01146, +0.01737] | -0.001513 [-0.001735, -0.001296] |
| CM4IR | Split ungated BlockJS | — | -0.00728 [-0.00929, -0.00544] | +0.000389 [+0.000243, +0.000538] |
| CM4IR | Unsplit ungated BlockJS | — | -0.01387 [-0.01611, -0.01176] | +0.000011 [-0.000171, +0.000196] |
| PnP-CM | Split ordered | +0.0 [+0.0, +0.0] | +0.00000 [+0.00000, +0.00000] | +0.000000 [+0.000000, +0.000000] |
| PnP-CM | Unsplit ordered | +0.0 [+0.0, +0.0] | -0.00524 [-0.00604, -0.00443] | +0.000024 [-0.000098, +0.000149] |
| PnP-CM | Split ungated BlockJS | — | +0.00000 [+0.00000, +0.00000] | +0.000000 [+0.000000, +0.000000] |
| PnP-CM | Unsplit ungated BlockJS | — | -0.00524 [-0.00604, -0.00443] | +0.000024 [-0.000098, +0.000149] |

Each difference is the validator minus its comparator. Brackets contain paired 97.5% intervals. The two locked quality margins are a PSNR decrease of at most 0.02 dB and an LPIPS increase of at most 0.001. The safety guarantee concerns accepted harmful LR edits under known Gaussian noise.

## Budget and mechanism checks

The four pipelines recorded 4,800 model calls in total. The empirical selection/validation noise correlation was -0.00069.

- CM4IR gained 181 certifications and lost 0 on the identical split candidate. The validator withheld 90 proposals that would have reduced clean LR MSE. Mean achieved validator drift was 0.00218750. The largest offered drift error was 2.00e-08. Before gating, the split-vs-unsplit quality differences were -0.00659 [-0.00758, -0.00562] dB and -0.000378 [-0.000494, -0.000262] LPIPS.
  The retrospective shared-action control edited 210 images with both views and used both anchors elsewhere. It matched realized per-image drift to 3.80e-08. Its changes were -0.00584 [-0.00683, -0.00487] dB PSNR and -0.000423 [-0.000536, -0.000310] LPIPS.
- PnP-CM gained 0 certifications and lost 0 on the identical split candidate. The validator withheld 0 proposals that would have reduced clean LR MSE. Mean achieved validator drift was 0.00312500. The largest offered drift error was 1.98e-08. Before gating, the split-vs-unsplit quality differences were -0.00524 [-0.00604, -0.00443] dB and +0.000024 [-0.000098, +0.000149] LPIPS.
  The retrospective shared-action control edited 300 images with both views and used both anchors elsewhere. It matched realized per-image drift to 3.84e-08. Its changes were -0.00524 [-0.00604, -0.00443] dB PSNR and +0.000024 [-0.000098, +0.000149] LPIPS.

Frozen protocol (`fission_bicubic_lock.json`) · [Paired scores](../index.csv) (`runs/afhq_bicubic_scores/per_image.csv`) · Summary (`runs/afhq_bicubic_scores/summary.json`) · Audit (`runs/afhq_bicubic_scores/audit.json`) · Reproduction (`AFHQ_BICUBIC_REPRODUCE.md`)
