"""A1 for bicubic x4. This file only needs PyTorch and caller-supplied neural networks.

The evaluated runner uses the group's archived SRConv. This compact version
supports that API with 'op=' or uses its own thin separable SVD by default.
The latter has a different rounding path. It does not require legacy modules.
"""
import torch
from math import sqrt

class Bicubic4:
    """Thin SVD of the 16-tap Keys degradation on a 256x256 RGB image."""
    def __init__(self,device='cpu',dtype=torch.float32):
        k=(torch.arange(16,dtype=torch.float64)-7.5).abs()/4
        taps=torch.where(k<=1,1.5*k**3-2.5*k**2+1,-.5*k**3+2.5*k**2-4*k+2)
        taps/=taps.sum()
        j=4*torch.arange(64)[:,None]+torch.arange(16)-6
        index=torch.where(j<0,-j-1,torch.where(j>=256,511-j,j))
        mat=torch.zeros(64,256,dtype=torch.float64)
        mat.scatter_add_(1,index,taps.expand(64,16))
        u,s,vt=torch.linalg.svd(mat,full_matrices=False)
        self.u=u.to(device=device,dtype=dtype)
        self.v=vt.T.contiguous().to(device=device,dtype=dtype)
        self.s=(s[:,None]*s[None,:]).flatten().repeat_interleave(3).to(device=device,dtype=dtype)
    def singulars(self):
        return self.s
    @staticmethod
    def pack(x):
        return x.permute(0,2,3,1).flatten(1)
    @staticmethod
    def unpack(v):
        return v.view(-1,64,64,3).permute(0,3,1,2)
    def Vt(self,x):
        return self.pack(self.v.T @ x.view(-1,3,256,256) @ self.v)
    def Ut(self,y):
        return self.pack(self.u.T @ y.view(-1,3,64,64) @ self.u)
    def add_zeros(self,v):
        return v # Thin basis stores the row block only
    def V(self,v):
        return (self.v @ self.unpack(v) @ self.v.T).flatten(1)
    def A(self,x):
        return (self.u @ self.unpack(self.Vt(x)*self.s) @ self.u.T).flatten(1)
    def A_pinv_add_eta(self,y,eta=0.):
        return self.V(self.Ut(y)*self.s/(self.s.square()+eta))

def levels(sd,device):
    if sd==.025:i,gamma=400,.7
    elif sd==.05:i,gamma=250,.2
    else:raise ValueError("A1 tested sigma values are 0.025 and 0.050. Supply explicit 'times' to run a different schedule.")
    beta=torch.linspace(.0001,.02,1000,device=device,dtype=torch.float64).float()
    a=(1-beta).cumprod(0)[i+1:i+2]
    result=[]
    for _ in range(4):
        result.append((1-a).sqrt().clamp(.002,80.))
        a=(a*(1+gamma)).clamp(0,.9999)
    return result

def cm_call(network,u,t,i=None):
    """Consistency-distilled UNet in the release's signed data parameterization."""
    skip=.25/((t-.002)**2+.25)
    scale=1/(t.square()+.25).sqrt()
    out=(t-.002)*.5/(t.square()+.25).sqrt()
    return (skip*u+out*network(scale*u,(250*t.log()).expand(len(u)))).clamp(-1,1)

@torch.inference_mode()
def restore(y, sigma, network, *, drunet=None, mode='split', seed=1234,
            op=None, times=None, fields=None, decode=cm_call, return_trace=False):
    """Restore a single [1,3,64,64] floating point RGB observation in unit scale.
    Leave simulated values outside [0,1] unclipped. Inputs must be on the same
    device as the models. Both models should be in eval mode. 'network' expects
    (scaled input, log time), 'drunet' expects RGB and sigma as four channels.
    Pass 'decode' if the CM already wraps its own boundary scaling.

    split: four 256x256 CM calls. loop: three CM calls plus one 64x64 DRUNet call.
    pre: ablation using denoised readings throughout. native: four-call reference.
    plain3: three-slot reference with the same terminal DRUNet correction.
    common: loop with a scalar gain. local: experimental detail interpolation.
    boost: keep the same measured correction and increase the Q component by 15%.
    """
    if y.shape!=(1,3,64,64) or y.dtype!=torch.float32 or not sigma>0:
        raise ValueError('Expected one float32 RGB observation at 64x64 and positive sigma')
    if mode not in ('split','loop','pre','native','plain3','common','local','boost'):raise ValueError(mode)
    hybrid=mode not in ('split','native')
    op=Bicubic4(y.device) if op is None else op
    ts=levels(sigma,y.device) if times is None else times
    if fields is None:
        fields=[torch.randn((1,3,256,256),generator=torch.Generator(device=y.device).manual_seed(seed+j),
                            device=y.device) for j in (1,2,3,4)]
    assert len(ts)==len(fields)==4
    sv=op.singulars()
    row=lambda z:op.Vt(z)[:,:sv.numel()]
    lift=lambda a:op.V(op.add_zeros(a)).view_as(fields[0])
    v=(2*y-1).flatten(1)
    measurement=op.Ut(v)/sv
    q=(2*sigma)/sv
    if mode=='common':q=q.mean()
    if hybrid:
        if drunet is None:raise ValueError('A DRUNet color model is required by loop and pre')
        z=(2*drunet(torch.cat([y,torch.full_like(y[:,:1],sigma)],1))-1).flatten(1)
        estimate=op.Ut(z)/sv
    first=1 if hybrid else 0
    hist=[]
    for i in range(first,4):
        t=ts[i]
        if i==first:
            h=t*fields[i]
            a=measurement
        else:
            h=x+(sqrt(.99)*t/ts[i-1])*(x-u)+.1*t*fields[i]
            b=row(x)
            a=b+(t/q).clamp(max=1.)*(measurement-b)
        if mode in ('native','plain3'):
            if i==first:u=op.A_pinv_add_eta(v,eta=0.).view_as(h)+h
            else:u=h-op.A_pinv_add_eta(op.A(x)-v,eta=0.).view_as(h)
        elif mode=='split' and i==0:
            u=h+lift(measurement-t*row(fields[0]))
        else:u=h+lift((estimate if mode=='pre' else a)-row(h))
        x=decode(network,u,t,i)
        if return_trace or mode=='local':hist.append((u,x))
    if mode=='local':
        from detail import update
        x=update(op,[state[1] for state in hist],z,.15,0.,'local')
    elif mode=='boost':
        base=x+.65*op.A_pinv_add_eta(z-op.A(x),eta=0.).view_as(x)
        x=(base+.15*(x-lift(row(x)))).clamp(-1,1)
    elif hybrid:
        x=(x+.65*op.A_pinv_add_eta(z-op.A(x),eta=0.).view_as(x)).clamp(-1,1)
    output=(x+1)/2
    return (output,hist) if return_trace else output
