from report_tables import *
from retention_page import retention,endpage
def abstract():
    return ('When a solver reuses a noisy observation, which update matters most? We perturb one use of the observation in two four-call restorers. At σ = 0.050 the contrast between opposite and aligned perturbations grew from call 2 to call 4 in CM4IR and shrank in PnP-CM. The difference in those changes averaged 1.355 dB across nine development images and two tasks. A control matching effective noise still left a 0.156 dB gap. Small probes predicted the direction of larger changes more reliably than their magnitude. These findings describe specific solver schedules under simulated noise.')
def results(a):
    primary(a)
    a.h('Secondary prediction')
    a.p('We expected D to exceed 0.05 dB at call 4 for CM4IR and call 2 for PnP-CM. All four operator-specific means cleared this descriptive threshold. For PnP-CM at call 4, D was just 0.009 dB on bicubic and 0.045 dB on blur. These small endpoint contrasts motivate checking the displacement produced by the data step before interpreting the difference as a property of the denoiser.')
    comparison(a)
    a.h('A large sign contrast need not imply a large gain')
    a.p('The largest contribution came from Kodak 4. Excluding it reduced the primary mean from 1.355 to 1.042 dB. Differences remained positive on each operator for each image at the primary setting. Independently computing the contrasts from MSE gave a maximum discrepancy below 0.000004 dB per image. Enumerating the 19,683 ordered stratified resamples gave a 95% interval of 0.817 to 2.017 dB.')
    a.p('Consider CM4IR under blur at call 4. Against the unperturbed output, moving opposite to the noise gained only 0.054 dB. Moving along the noise lost 1.673 dB. The resulting 1.727 dB difference measures sensitivity to sign. It would substantially overstate the benefit attainable by removing the error. At call 2 both directions hurt, by 0.136 and 0.667 dB respectively.')
    a.p('Pixel and feature distances can also disagree. In bicubic CM4IR at call 2 the opposite impulse gained 0.284 dB over the aligned impulse, yet VGG LPIPS increased by 0.0147. Reporting only the pixel contrast would hide that cost.')
    a.h('Do the tested doses cover the same input changes?')
    a.p('We checked the range of first-input RMS displacements across the three doses separately for each sign and observation. On bicubic PnP-CM at σ = 0.050, even the largest late displacement reached only 68.6–68.8% of the smallest early one in all 24 sign and observation pairs. At σ = 0.025 the ratio was 78.5–78.7%. Matching those displacements requires new doses. The other three task and solver combinations had overlapping ranges, which alone cannot ensure equal direction or spectrum.')
    mechanistic(a)
    a.p('On bicubic inputs, the immediate CM4IR displacement is the same at both calls, but the output retained 38% of its RMS at call 2 and 83% at call 4. For PnP-CM the initial displacement itself fell by a factor of about 15. Thus the PnP-CM pattern is partly explained by the data step. It cannot be attributed solely to the learned prior.')
    a.h('5.2    Matched noise still leaves a gap')
    a.p('At the primary setting, subtracting the matched control from the residual direction gave '+interval(Z['R'])+' dB. This met the prespecified −0.05 dB threshold with an upper limit below zero. Effective-noise RMS matched to within 10⁻⁹. The largest mean deficits occurred at call 4 in CM4IR, 0.475 dB for bicubic and 0.503 dB for blur. A scalar noise level cannot fully explain this difference. Frequency content and first-state displacement remain possible causes.')
    prediction(a)
    tr=get('retention_summary.json')
    retention(a,retention_conclusion(tr))
    endpage(a,
        'The most consistent finding is the separation between immediate and downstream effects. In the earlier Oxford grid the input and output error changes disagreed in 60 of 160 image-level pairs. Only one pair changed sign when moving from the measured output to the whole output. Much of the reversal already occurred within measured coordinates. This count is descriptive because each image contributes ten levels.',
        'First repeat the comparison at equal RMS displacement of the first affected state. Match energy within singular-value bands and test additional penalty schedules. If the timing contrast vanishes, narrow the conclusion to differences in data-step scaling. If it persists, freeze the remaining hypothesis on development data before testing new identities. Do not infer a deployable rule from an oracle contrast.')
def retention_conclusion(tr):
    return 'The mean gap passed the weaker criterion for both tasks. On Kodak 4 under blur at σ = 0.025, the input preferred half retention and the output preferred full retention. The difference cost 0.650 dB. This counterexample rules out extending the strict ordering to full-rank blur. No reversal appeared in the 21 super-resolution captures. That finite panel cannot establish a universal law.'

