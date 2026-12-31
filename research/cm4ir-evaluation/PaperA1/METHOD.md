# A1 • Measured feedback in few-step consistency restoration

Research note, 30 December 2026. The results are internal. The word “candidate” denotes a procedure designed and tested here. Priority remains open.

## Question

A previous diagnostic study changed which noisy measurement the last step shared with its history. That intervention required multiple observations to identify an interaction. Here the solver gets one reading. The practical question is whether its signed residual should drive both the directly measured coordinates and those that must be supplied by the prior.

## Problem and notation

Use an RGB signal $x_*$ in signed coordinates, a full-row-rank bicubic operator $A$ of size $12288\times196608$ and a single observation

$$y=Ax_*+2\sigma\varepsilon,\quad \varepsilon\sim\mathcal N(0,I),\qquad \sigma\in\{0.025,0.050\}.$$

The multiplier two converts the unit-scale standard deviation to signed coordinates. Keep measurements untruncated. The image itself is in $[-1,1]$. The benchmark uses the group's checked SRConv implementation. Its thin SVD is $A=USV^\top$, with $s_i>0$ on the measured block. Write

$$P=VV^\top=A^\dagger A,\quad Q=I-P,\quad m=S^{-1}U^\top y,\quad q_i=2\sigma/s_i.$$

$P$ keeps the part of an image determined by a noiseless observation. $Q$ contains all directions the sensor cannot distinguish. This is a linear-algebraic split. It is not a hard Fourier cutoff. There are 12,288 measured and 184,320 unmeasured coordinates. All formulas apply to the given linear operator. Replacing it with a different resize implementation changes the problem.

## Algorithm

The four CM4IR time points follow the released schedule. A1 in its 3+1 configuration keeps slots 2, 3 and 4, numbered from 1. Each $f_\theta$ call uses the consistency model with boundary scaling, the release time conditioning and output clipping. The independent fields $\xi_j$ use the same slot seeds for all methods in the comparison. Initialize at the first retained slot $j_0$ by

$$u_{j_0}=Vm+t_{j_0}Q\xi_{j_0},\qquad x_{j_0}=f_\theta(u_{j_0},t_{j_0}).$$

For each remaining time point $j$, with $\eta=0.1$, compute

$$h_j=x_{j-1}+\sqrt{1-\eta^2}\frac{t_j}{t_{j-1}}(x_{j-1}-u_{j-1})+\eta t_j\xi_j,$$
$$G_j=\operatorname{diag}\!\left(\min(1,t_j/q_i)\right),\qquad a=V^\top x_{j-1},$$
$$u_j=Qh_j+V[a+G_j(m-a)],\qquad x_j=f_\theta(u_j,t_j).$$

The signed feedback and the new artificial noise enter only through $Q$. The measurement and the previous prediction mix in $P$. The raw observation remains present through the CM sequence.

The final auxiliary pass uses a separately pretrained color DRUNet on $64\times64$ pixels. It receives the unit-scale measurement and a constant noise channel. Convert the estimate back to signed coordinates, $z=2D((y+1)/2,\sigma)-1$. Output

$$\hat x=\operatorname{clip}_{[-1,1]}\left(x_4+b A^\dagger(z-Ax_4)\right),\qquad b=0.65.$$

This auxiliary call can be evaluated first. Its result enters the primary method only at the end. The four-CM variant uses $j_0=1$ and returns $x_4$ directly. The initialization uses the full $m$ in either case. Input choices, noise levels and all random seeds were fixed before each evaluation. No network was trained or fine-tuned.

## What the gain optimizes

**Proposition 1.** Let $D_q=\operatorname{diag}(q_i)$ with every $q_i>0$ and $t\geq0$. Among all real square matrices $G$ on the measured block, the unique minimizer of

$$\min_G \|I-G\|_F^2 \quad\text{subject to}\quad \|G D_q\|_{2\to2}\le t$$

is $G_*=\operatorname{diag}(\min(1,t/q_i))$.

**Proof.** The norm constraint implies $\|Ge_i\|_2\le t/q_i$ for every coordinate vector. The objective sums the squared distances of these columns from $e_i$. Projection of $e_i$ onto its closed ball gives the unique closest vector $\min(1,t/q_i)e_i$. This yields a lower bound even for a general nondiagonal matrix. Stacking the projected columns produces a diagonal matrix whose product with $D_q$ has maximum singular value at most $t$. It therefore attains the bound, with uniqueness from the column projections.

The criterion penalizes departure from a full measurement replacement under a **direct** noise constraint. If the incoming prediction is held fixed, the injected noise covariance on this path has largest eigenvalue at most $t^2$. For the same $y$, the mixing step contracts changes of the previous row vector by at most $\max_i(1-g_i)$. Neither statement bounds total noise after initialization, through the history or after the nonlinear decoder. The first retained slot has no gain cap. In particular, computing the cap at every nominal slot for diagnostics does not mean every slot applied it.

**Why this is not a risk-optimality theorem.** Let $e=a_i-(V^\top x_*)_i$ and $n=m_i-(V^\top x_*)_i$ in one coordinate. Set $r=\mathbb E[e^2]$, $v=\mathbb E[n^2]=q_i^2$ and $c=\mathbb E[en]$. The risk after mixing is

$$R(g)=(1-g)^2r+g^2v+2g(1-g)c.$$

If $r+v-2c>0$, the risk-minimizing convex weight is the projection of $(r-c)/(r+v-2c)$ onto $[0,1]$. If the denominator is zero then $e=n$ almost surely and every weight ties. An ideal prior with $r=0$ wants $g=0$ for noisy measurements, even when the cap allows full replacement. With a reused measurement, setting $c=0$ lacks justification. This is the connection to Paper B. The cap avoids estimating this unknown covariance, at the cost of a weaker guarantee. The common-gain control replaces every $q_i$ by their mean. Its direct worst-direction scale can exceed the chosen budget even when its empirical LPIPS is better.

## What the endpoint corrects

**Proposition 2.** Let $C_b(x)=x+bA^\dagger(z-Ax)$ before clipping. Then

$$PC_b(x)=(1-b)Px+b A^\dagger z,\qquad QC_b(x)=Qx.$$

For two inputs with a common $z$, the squared distance after the update is

$$\|C_b(x)-C_b(x')\|^2=(1-b)^2\|P(x-x')\|^2+\|Q(x-x')\|^2.$$

**Proof.** Substitute $A^\dagger A=P$. Use $P^2=P$, $Q A^\dagger=0$ and orthogonality. This identity shows why the auxiliary call cannot by itself account for a difference in the unmeasured component before clipping. With $b=0.65$, 35% of the amplitude of a measured discrepancy remains. The corresponding squared factor is 0.1225.

Let $e=x-x_*$ and $u=A^\dagger(z-Ax)$. For $N$ scalar intensities the exact signed-scale change in MSE before clipping is

$$\Delta(b)=\left(2b\langle Pe,u\rangle+b^2\|u\|^2\right)/N.$$

This follows by expansion and $Pu=u$. The recorded unit-scale values use $e/2$ and $u/2$. Clipping cannot increase Euclidean distance to a target in the image box. Thus $\Delta(b)<0$ is sufficient for a strict MSE reduction. For $b>0$ and $u\ne0$, this condition is equivalent to $b<-2\langle Pe,u\rangle/\|u\|^2$. The unconstrained optimum is half that upper endpoint. With $u=0$ there is no change. These checks require the reference image and give no per-image inference rule. They have no direct LPIPS implication. Clipping can move information across $P$ and $Q$.

The first sample stored the sufficient statistics for the two five-call controls. The additional LSUN experiment recorded them directly on the primary 3+1 trajectory. Both include explicit numerical projection-leakage checks.

## Interventions and a secondary detail update

In the additional panel, the positive and negative feedback controls change only the final pre-decoder input by $\pm d$ with

$$d=P\sqrt{1-\eta^2}(t_4/t_3)(x_3-u_3).$$

All prior inputs and fields are shared. The exact symmetric excess in *pre-decoder* squared error, averaged over the two signs relative to the center, is $\|d\|^2$. The output of a nonlinear CM need not preserve this ordering. The experiment reports both signs after decoding. The three-step reference instead uses the released CM4IR update at slots 2 through 4 and exactly the same final LR correction. This contrast estimates the joint effect of the initialization and projected recurrence.

For a secondary experiment, keep the measured correction fixed and recycle the two earlier predictions. Let $v=Qx_4$ and $w=Q[x_4+\alpha(x_3-x_4)+\beta(x_2-x_4)]$. For the local rule let $M$ be an average over channels and a centered 15-by-15 window excluding padded entries. Set

$$h=\operatorname{clip}_{[0.65,1.45]}\sqrt{\frac{M(v^2)+10^{-6}}{M(w^2)+10^{-6}}},\qquad x' = C_{0.65}(x_4) + Q(h\odot w)-v.$$

Clip $x'$ at the end. The second projection is essential because spatial weighting need not commute with $Q$. Exactly in linear arithmetic, $Ax'=A C_{0.65}(x_4)$ before clipping. The local rescaling is approximate. The outer projection and overlapping windows preclude exact local energy preservation. The primary detail candidate uses $(\alpha,\beta)=(0.15,0)$. The free control takes $h=1$ and omits the redundant extra projection. The global control uses $\|v\|/\|w\|$ with a denominator floor. More aggressive local variants and a direct detail amplification control remain in the logs. Their descriptive outcomes cannot replace the primary result.

## A chance observation and a separate prediction

The attribute changed in the last panel is the amplitude of the already predicted detail. Let $c=C_{0.65}(x)$ for the hybrid and $c=x$ for CM4IR with time offsets. Set $v=Qx$. Consider a fixed $a=0.15$ and return $\operatorname{clip}(c+a v)$. The comparison changes no neural call. In exact arithmetic $Av=0$ and $Qc=v$. Thus, before clipping,

$$\|c+av-x_*\|^2-\|c-x_*\|^2=a\|v\|^2(2+a-2\lambda),\qquad
\lambda=\frac{\langle Qx_*,v\rangle}{\|v\|^2}.$$

For nonzero $v$ and positive $a$, improvement requires and suffices that $\lambda>1+a/2$. With $v=0$ there is no intervention. The coefficient $\lambda$ is the product of directional agreement and the ratio of reference to predicted detail norms. A prediction being low in energy alone is insufficient. If the estimated orientation is poor, amplifying it can make the result worse.

The benchmark is clipped on both sides of the comparison. Let $L(w)$ be MSE and let $g(w)=L(w)-L(\operatorname{clip}(w))\ge 0$. Put $\Delta=L(c+av)-L(c)$. The actual change is

$$\Delta+g(c)-g(c+av)\ \le\ \Delta+g(c).$$

The right side gives a sufficient sign test. It is stricter than a negative unclipped difference whenever baseline clipping has already removed loss. For finite precision we use the actual inner product of $c-x_*$ and $v$ to evaluate the bound. The archive also records the error of the exact-projector approximation. No reference enters the reconstruction. The noisy linear sensor cannot identify $\lambda$ from a single realization by itself.

The paired interaction is the change induced by amplification for A1 minus the change induced by the same amplification for the tuned CM4IR comparator. A common benefit would motivate a general postprocessing control. A differential benefit would motivate further study of prior-dependent calibration. Neither interpretation certifies human preference. The exploratory coefficient was tested on a fresh panel only after its selection. No sweep of this coefficient was performed on that panel.

## Established ingredients and attribution

- [Garber and Tirer, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Garber_Zero-Shot_Image_Restoration_Using_Few-Step_Guidance_of_Consistency_Models_and_CVPR_2025_paper.pdf) introduced the short consistency trajectory, backprojection and signed residual used here. [Supplement, Table 5](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Garber_Zero-Shot_Image_Restoration_CVPR_2025_supplemental.pdf) supplies the LSUN time offsets. The [release script](https://github.com/tirer-lab/CM4IR/blob/e5fe0a02ea63184a26ac34a1c504818d26b3c592/evaluate_CM4IR.sh) leaves the SR offsets commented. We include both configurations. There is no claim of an official face result.
- [DDRM](https://arxiv.org/abs/2201.11793) uses spectral coordinates and compares diffusion and lifted measurement noise. [DDNM and DDNM+](https://arxiv.org/abs/2212.00490) separate measured and null directions and scale noisy corrections. The [DDNM code](https://github.com/wyhuai/DDNM/blob/main/functions/svd_operators.py) includes a close thresholded gain with its own schedule and noise injection. Treat the cap, the split and the elementary quadratic identities as prior or standard ingredients.
- [DPIR](https://arxiv.org/abs/2008.13751) provides the additional trained color DRUNet. The four-iteration DPIR run is the group's adaptation. [PnP-CM](https://github.com/MerveGulle/PnP-CM/tree/c1bfb46e8f22442e871ab9e83310eb6d98fb6acb) supplies code for the operator and model loading plus the face prior. See also [iteratively preconditioned guidance](https://openaccess.thecvf.com/content/CVPR2024/papers/Garber_Image_Restoration_by_Denoising_Diffusion_Models_with_Iteratively_Preconditioned_Guidance_CVPR_2024_paper.pdf) for adapting fidelity guidance.
- [Zhang et al., CVPR 2018](https://arxiv.org/abs/1801.03924) introduced the deep-feature perceptual metric. We score with VGG LPIPS. These values can differ across backbones, crops, and scaling conventions.

The contribution to evaluate is how signed feedback, repeated measurement mixing and use of the auxiliary prior are allocated under a four-call budget. The strongest evidence comes from matched interventions, particularly any case where a simple control rivals or beats the full rule. This targeted reading does not establish novelty or state of the art.
