"""One-read, four-prior-call SR update. No access to reference images or proxy labels.

The A operator follows the SRConv API. All measurement data are in the signed
coordinates of the prior. sigma denotes noise SD in these same coordinates.
"""
import torch

def split_restore(y, op, sigma, times, fields, denoise, *,
                  start=0., later=0., gain=1., carry=1., history=0.,
                  rule='cap', damp=0., eta=.1, extra=0., tail=0., trace=False):
    assert len(times)==len(fields)==4 and sigma>0
    shape=fields[0].shape
    singular=op.singulars()
    n=singular.numel()
    coords=lambda h:op.Vt(h)[:,:n]
    lift=lambda a:op.V(op.add_zeros(a)).view(shape)
    obs=op.Ut(y)/singular
    q=sigma/singular
    if rule=='scalar':q=q.mean()
    z0=coords(fields[0])
    t0=times[0].clamp(.002,80.)
    var0=(t0.square()-q.square()).clamp_min(0)
    br=obs+start*var0.sqrt()*z0
    u=t0*fields[0]+lift(br-t0*z0)
    x=denoise(u,t0,0)
    states=[(x,u)] if trace else None
    px_old=None
    confidence=None
    for j in range(1,4):
        t=times[j].clamp(.002,80.)
        k=t*((1-eta**2)**.5)/times[j-1]
        px=coords(x)
        null_factor=carry[j-1] if isinstance(carry,(tuple,list)) else carry
        full=x+null_factor*k*(x-u)+eta*t*fields[j]
        if extra:
            full=full+extra*((-1)**j)*t*fields[0]
        z0=-(1-eta**2)**.5*z0+eta*coords(fields[j]) if later else z0
        a=gain[j-1] if isinstance(gain,(tuple,list)) else gain
        fraction=(a*t/q).clamp(0,1)
        if rule=='fixed':fraction=torch.ones_like(q)*a
        if rule=='ridge':fraction=(a*t)**2/((a*t)**2+q*q)
        if rule=='power':fraction=fraction.square()
        center=px
        if px_old is not None and history:
            center=px+history*(px-px_old)
        if rule=='budget':
            # Optional heuristic. Estimate residual power at nearby singular values.
            bins=((singular/singular.max())*12).long().clamp(0,11)
            h=torch.zeros((1,12),device=y.device)
            freq=h.scatter_add(1,bins[None],torch.ones_like(obs)).clamp_min(1)
            v=h.scatter_add(1,bins[None],((obs-px)/q)**2)/freq
            confidence=(v[:,bins].clamp(.1,1.)+1)/2
            fraction=(1-(1-fraction**2)/confidence).clamp_min(0).sqrt()
        if rule=='tracking':
            # Subtract the part of the inherited step that is purely injected noise.
            deviation=br-(obs if j==1 else px_old+last_ratio*(obs-px_old))
            row=px+fraction*(obs-px)-k*deviation
        else:
            row=center+fraction*(obs-center)
        if later:
            row=row+later*(t*t-(fraction*q)**2).clamp_min(0).sqrt()*z0
        if damp:
            row=row+damp*k*(px-br)
        if tail and j==3:row=row+tail*k*(px-br)
        u=full+lift(row-coords(full))
        x=denoise(u,t,j)
        px_old=px
        last_ratio=fraction
        br=row
        if trace:states.append((x,u))
    return states if trace else x

