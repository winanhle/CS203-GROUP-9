# Blind AFHQ confirmation with band-restricted Gaussian validation

On 200 remaining AFHQ cats, band-restricted validation certified 73/200 CM4IR proposals versus 58/200 with the matched full-spectrum gate. Against unsplit blind BlockJS, PSNR changed by -0.02003 dB and LPIPS by +0.000554. The PSNR interval crossed the locked margin, so noninferiority was unresolved. The LPIPS criterion passed.

## Evidence and conclusion

200 previously unused AFHQ validation cats, bicubic ×4, identical Cat-256 L2 weights, 4 NFE per CM4IR policy, hidden white Gaussian σ = 0.025, and 0.003125 offered LR RMS drift. The scale bound was identical in the matched band-only and full-spectrum regional gates. The blind guarantee is per fixed clean image over the observation and the added randomness.

PSNR versus unsplit blind BlockJS was -0.02003 [-0.02249, -0.01780] dB. LPIPS was +0.000554 [+0.000351, +0.000756]. Coverage versus matched full-spectrum was +7.5 [+2.5, +12.5] percentage points. Coverage improved relative to the matched full-spectrum regional gate.

Band-only before gating was -0.01372 [-0.01509, -0.01249] dB versus unsplit. Full-spectrum before gating was -0.00977 [-0.01105, -0.00850] dB. Mean band and full auxiliary LR RMS were 0.00412 and 0.00823. The band-only gate had 0 observed harms, compared with 23 for the ungated band proposals.

In development, the pre-gate PSNR changes at band amplitudes 0.5, 0.75, 1 were -0.01396, -0.03280, -0.06082 dB, respectively. This fixed-band sweep isolates the effect of auxiliary amplitude on those proposals.

In a secondary comparison, the fixed full-spectrum regional policy changed PSNR by -0.017547 [-0.019954, -0.015291] dB and LPIPS by -0.000446 [-0.000701, -0.000190] against unsplit blind BlockJS. The PSNR lower endpoint only narrowly remained within the numerical margin. With 200,000 bootstrap draws its lower endpoint was -0.019935 dB. A paired t interval gave -0.019900 dB. The lower endpoint was below the margin in 10/200 leave-one-image-out t calculations. These checks characterize sensitivity on this cohort. The locked primary quality comparison was the band-only arm.

The target-aware audit-only policy attained -0.01335 [-0.01474, -0.01210] dB and +0.000378 [+0.000202, +0.000552] LPIPS by choosing the better-PSNR candidate only when it did not increase clean LR loss. It applied 175 proposals. It offers a ceiling for PSNR on this cohort under the same proposal and zero observed harm.

The synthetic harmful-edit stress test counted 136/30,000 false acceptances with the valid bound, versus 1114/30,000 when omitting the tail allowance.

Frozen confirmation (`blind_band_holdout_lock.json`) · [Paired per-image scores](../index.csv) (`runs/blind_band_holdout/per_image.csv`) · Summary (`runs/blind_band_holdout/summary.json`) · Interval sensitivity (`runs/blind_band_holdout/interval_sensitivity.json`) · Reproduction (`BLIND_BAND_REPRODUCE.md`)
