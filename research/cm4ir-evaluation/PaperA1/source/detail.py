"""Post-processing of three stored CM outputs, with no extra neural evaluation."""
import torch
from torch.nn import functional as F

def detail(op,states,base,alpha,beta,kind):
    """Update Q before clipping. base must be pre-clipping and contains the row correction."""
    x=states[-1]
    n=op.singulars().numel()
    def q(v):
        return v-op.V(op.add_zeros(op.Vt(v)[:,:n])).view_as(v)
    a=q(x)
    b=q(x+alpha*(states[1]-x)+beta*(states[0]-x))
    if kind=='norm':
        b=b*(a.square().mean()/b.square().mean().clamp_min(1e-16)).sqrt()
    elif kind=='local':
        def power(v):
            return F.avg_pool2d(v.square().mean(1,keepdim=True),15,1,7,count_include_pad=False)
        b=q(b*((power(a)+1e-6)/(power(b)+1e-6)).sqrt().clamp(.65,1.45))
    elif kind=='free':pass
    elif kind=='high':
        b=b*1.08
    else:raise ValueError(kind)
    return (base+(b-a)).clamp(-1,1)
def update(op,states,z,alpha,beta,kind):
    x=states[-1]
    base=x+.65*op.A_pinv_add_eta(z-op.A(x),eta=0.).view_as(x)
    return detail(op,states,base,alpha,beta,kind)
