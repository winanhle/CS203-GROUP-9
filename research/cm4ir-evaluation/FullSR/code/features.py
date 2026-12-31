"""Observable calibration features for 4x bicubic super-resolution. No model calls."""
import torch
def evidence(y,sd):
    # y is a 1 x 3 x 64 x 64 tensor on the unit scale without clipping
    assert y.shape==(1,3,64,64)
    x=y.to(torch.float64)
    parts=[]
    for c in [x.mean(1,keepdim=True),x-x.mean(1,keepdim=True)]:
        for gap in (1,2,4,8):
            dx=c[:,:,:,gap:]-c[:,:,:,:-gap]
            dy=c[:,:,gap:,:]-c[:,:,:-gap,:]
            parts.append((dx.square().mean()+dy.square().mean())/2)
    return torch.stack(parts)
def vec(moments,energy,domain,sd):
    # The linear mean over three color channels has noise variance sigma^2/3.
    import math
    p=[math.log(max(x-2*sd**2*(1/3 if j<4 else 2/3),0.)+(sd*.25)**2) for j,x in enumerate(moments)]
    l=math.log(max(energy,1e-12))
    bed=float(domain=='bed')
    high=float(sd>.04)
    return [bed,high,bed*high,l,p[0]-l,p[1]-p[0],p[2]-p[1],p[3]-p[2],p[4],p[7]-p[4]]
def apply_coef(fit,features):
    raw=fit['intercept']+sum(w*(x-u)/s for w,x,u,s in zip(fit['w'],features,fit['mean'],fit['scale']))
    return max(-.25,min(.50,raw))
