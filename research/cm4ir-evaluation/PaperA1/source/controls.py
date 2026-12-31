"""Matched three-CM controls for the second LSUN panel. No reference input."""
from evaluate import params,decode
from math import sqrt

def truncated(c):
    """CM4IR update with the same final three slots as the proposed method."""
    op=c.op
    ts=params(c,'cm',1.).ts
    for j in (1,2,3):
        t=ts[j].clamp(.002,80.)
        if j==1:
            u=op.A_pinv_add_eta(c.y,eta=0.).view_as(c.noise[j])+t*c.noise[j]
        else:
            correction=op.A_pinv_add_eta(op.A(x)-c.y,eta=0.).view_as(x)
            u=x-correction+(t*.1)*c.noise[j]+(t*sqrt(.99))*((x-u)/ts[j-1])
        x=decode(c,u,t,0.)
    return x

def measured_feedback(c,hist,weight):
    """Change only the measured part of the last signed feedback in a saved 3-call trajectory."""
    x,u=hist[1]
    v=hist[2][1]
    ts=params(c,'cm',1.).ts
    t=ts[3].clamp(.002,80.)
    op=c.op
    a=sqrt(.99)*t*(x-u)/ts[2]
    pa=op.A_pinv_add_eta(op.A(a),eta=0.).view_as(a)
    assert weight in (-1,1)
    moved=v+weight*pa
    return decode(c,moved,t,0.)

def common_gain(c,hist):
    """Replace the per-axis multiplier with a single gain. Reuse exact common states."""
    ts=params(c,'cm',1.).ts
    op=c.op
    s=op.singulars()
    m=op.Ut(c.y)/s
    avg=(2*c.sd/s).mean()
    lift=lambda r:op.V(op.add_zeros(r)).view_as(c.noise[0])
    row=lambda a:op.Vt(a)[:,:len(s)]
    start=3 if c.s==25 else 2
    if start==3:assert bool((ts[2].min()>=2*c.sd/s.min()).all())
    x,u=hist[start-2]
    for j in range(start,4):
        t=ts[j].clamp(.002,80.)
        g=(t/avg).clamp(0.,1.)
        a=row(x)
        r=a+g*(m-a)
        h=x+sqrt(.99)*t*(x-u)/ts[j-1]+.1*t*c.noise[j]
        u=h+lift(r-row(h))
        x=decode(c,u,t,0.)
    return x
