"""Tables and figures from the completed preregistered development design."""
import json
import pandas as pd
from typeset import P
O=P/'analysis'
get=lambda name:json.loads((O/name).read_text())
stats=get('summary.json')
AUD=get('audit.json')
SUP=get('supplement.json')
C=stats['contrasts']
Z=C['50_0.25']
F=stats['forecast']
G=stats['gates']
E=SUP['response']
def sign(z,n=3):
    return f'{z:+.{n}f}'.replace('-','−')
def interval(z,n=3):return f'{sign(z[0],n)} [{sign(z[1],n)}, {sign(z[2],n)}]'
def key(k,m):return ('SR ×4' if k=='sr' else 'Blur')+' / '+('CM4IR' if m=='cm' else 'PnP-CM')
def primary(a):
    a.page('Results   /   Stage and solver')
    a.heading('4    Does timing change the sign contrast?')
    a.p('Define D as the PSNR after an impulse opposite to the realized noise minus PSNR after the same dose along it. Define T as D at call 4 minus D at call 2. Our primary endpoint I subtracts the PnP-CM value of T from the CM4IR value, then averages the two operators within image. A positive I means a larger relative shift toward the last call for CM4IR. It does not rank reconstruction quality.')
    a.p('We prespecified σ = 0.050 and dose 0.25 for this comparison. To count as material, mean I had to reach 0.10 dB, the lower 95% limit had to exceed zero, and both operator means had to be positive. We averaged repeats before taking 20,000 paired bootstrap samples, drawing three images with replacement from each of three domains. All intervals condition on those domains and the selected schedules.')
    a.fig('timing.png','Early and late PSNR contrasts by solver and task')
    a.cap('Figure 2. Points show image means of D with 95% intervals. Each contrast uses the same prefix and internal noise. The connecting lines display the timing difference between the two tested calls.')
    rows=[]
    for k in ['sr','blur']:
        for m in ['cm','pnp']:
            base=f'{k}_{m}_'
            rows.append([key(k,m)]+[interval(Z[base+i]) for i in ['2','4','T']])
    a.table(['Task / solver','Call 2, D','Call 4, D','Change, T'],rows,[23,25,25,27],1,8.55,18)
    a.cap('Table 2. Paired differences in dB, with two-sided 95% intervals. Only the interaction averaged over both operators is primary. The individual cells and secondary outcomes are descriptive.')
    a.p(f"**Primary finding.** Mean I was {interval(Z['I'])} dB. It was {interval(Z['sr_I'])} dB for bicubic and {interval(Z['blur_I'])} dB for blur. The joint development criterion was {'met' if G['primary'] else 'missed'}. The combined interaction was positive for {Z['positive_I']} of nine images. Omitting any one image gave means between {min(Z['loo_I'].values()):.3f} and {max(Z['loo_I'].values()):.3f} dB.")
def comparison(a):
    a.page('Results   /   Robustness')
    a.heading('4.1    Individual images and dose sensitivity')
    a.fig('images.png','Per-image difference of timing contrasts at the primary setting')
    a.cap('Figure 3. Each vertical segment joins two operator-specific interactions for the same local ID. All nine images are included. Within each domain the labels correspond to the manifest in Table 1.')
    rows=[]
    for s in [25,50]:
        for d in [.05,.25,.5]:
            z=C[f'{s}_{d}']
            rows.append([f'{s/1000:.3f}',f'{d:.2f}',sign(z['sr_I'][0]),sign(z['blur_I'][0]),interval(z['I']),f"{z['positive_I']}/9"])
    a.table(['Noise σ','Dose','SR ×4','Blur','Mean I [95% interval]','I > 0'],rows,[13,11,14,13,34,15],1,9,17)
    a.cap('Table 3. Timing interactions in dB at all six noise and dose combinations. Dose is measured in multiples of σ. The same images recur across cells. The intervals are unadjusted.')
def mechanistic(a):
    a.page('Results   /   Competing explanations')
    a.heading('5    Which explanations survive?')
    a.h('5.1    How much signal reaches the network?')
    a.p('We split the response into two factors. The first divides the RMS change in the first affected input by the RMS of the measurement impulse. The second divides the RMS change in the final output by the first input change. A value below one for the latter means contraction in RMS. It says nothing by itself about whether reconstruction error improves.')
    rows=[]
    for k in ['sr','blur']:
        for m in ['cm','pnp']:
            p=[E[f'{k}_{m}_{j}'] for j in (2,4)]
            rows.append([key(k,m)]+[f"{v[z]:.3f}" for z in ['measurement_gain','output_gain'] for v in p]+[f"{v['null_share']*100:.1f}%" if k=='sr' else '—' for v in p])
    a.table(['Task / solver','Lift 2','Lift 4','Gain 2','Gain 4','Null 2','Null 4'],rows,[28,12,12,12,12,12,12],1,9,17)
    a.cap('Table 4. Exploratory ratios averaged over the two signed directions at the primary setting. Lift measures the first displacement. Gain measures subsequent transport. Null denotes the fraction of final displacement energy invisible to the forward operator. The full-rank blur has no such subspace.')
def prediction(a):
    a.h('5.3    Predicting a finite intervention from one small probe')
    a.p('For each direction let h be the output displacement at dose 0.05. Extrapolate the displacement by a factor of ten for dose 0.50. For the squared error, the linear term L then equals 20 (b · h)/n and the energy term E equals 100 ‖h‖²/n. All four forecasts use the same anchor. No target-dose displacement enters the forecast.')
    rows=[]
    for k,n in [('zero','Zero change'),('energy','Energy E'),('linear','Signed term L'),('full','L + E')]:
        y=F['mae_'+k]
        rows.append([n,f'{y[0]:.2f}',f'[{y[1]:.2f}, {y[2]:.2f}]',f"{100*F['sign_'+k][0]:.1f}%"])
    a.table(['Forecast','Absolute error','95% interval','Sign score'],rows,[32,22,26,20],1,9,16)
    a.cap('Table 5. Mean absolute forecast errors in MSE × 10⁶ across 1,008 paired rays, weighted equally by image after repeat averaging. Sign agreement assigns half credit for ties. The clean target makes L an oracle diagnostic.')
    a.p(f"The joint forecast {'met' if G['forecast'] else 'missed'} the requirement to lower absolute error by at least 10% against every alternative with all paired upper limits below zero. The difference against L alone was {interval(F['full_minus_linear'],2)} in the units of Table 5.")
def refs(a):
    a.h('References')
    for j,(s,u) in enumerate([
        ('T. Garber and T. Tirer. Zero-Shot Image Restoration Using Few-Step Guidance of Consistency Models (and Beyond). CVPR, 2025.','2412.20596'),
        ('M. Gülle, J. Yun, Y. U. Alçalar and M. Akçakaya. PnP-CM: Consistency Models as Plug-and-Play Priors for Inverse Problems. 2026 revision.','2509.22736'),
        ('Y. Song, P. Dhariwal, M. Chen and I. Sutskever. Consistency Models. ICML, 2023.','2303.01469'),
        ('B. Kawar, M. Elad, S. Ermon and J. Song. Denoising Diffusion Restoration Models. NeurIPS, 2022.','2201.11793'),
        ('Y. Wang, J. Yu and J. Zhang. Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model. ICLR, 2023.','2212.00490'),
        ('M. C. Bendel, S. K. Shastri, R. Ahmad and P. Schniter. Solving Inverse Problems using Diffusion with Iterative Colored Renoising. 2025.','2501.17468'),
        ('Z. Wang, H. Liu, J. Li and Z. Wei. NFCDS: A Plug-and-Play Noise Frequency-Controlled Diffusion Sampling Strategy for Image Restoration. 2026.','2601.21248'),
        ('R. Zhang et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR, 2018.','1801.03924')],1):
        a.ref(j,s,'https://arxiv.org/abs/'+u)

