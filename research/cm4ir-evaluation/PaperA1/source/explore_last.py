"""Second exploratory pass over the same six development images.
Shares the first two calls across all final-step alternatives. No additional test faces.
"""
from evaluate import *
X=ROOT/'followup'
D=X/'development'
# args: centering on the denoised measurement, row gain multiplier,
# null feedback, time multiplier, post coefficient, alternative Q operation.
grid={
 'loop':(), 'anchor':(1.,),'anti':(-.5,), 'anchor_half':(.5,),
 'extra':(1.5,), 'raise':(0.,1.1), 'lower':(0.,.9),
 'anchor_raise':(1.,1.1), 'anchor_lower':(1.,.9),
 'anchor_flat':(1.,1.,'flat'), 'flat':(0.,1.,'flat'), 'edge':(0.,1.,'edge'),
 'null_less':(0.,1.,.96),'null_more':(0.,1.,1.04),
 'time_up':(0.,1.,1.,1.05), 'time_down':(0.,1.,1.,.95),
 'temp_match':(0.,1.,.94,.94),'temp_raise':(0.,1.,1.06,1.06),
 'bump':(0.,1.,1.,1.,.65,'edge'),
 'q_shrink':(0.,1.,1.,1.,.65,'flat'),
 'q_less':(0.,1.,1.,1.,.65,'shrink'),
 'q_more':(0.,1.,1.,1.,.65,'amplify'),
 'last_mid':(0.,1.,1.,1.,.65,'last_mid'),
 'last_forward':(0.,1.,1.,1.,.65,'last_forward'),
 'gap':(0.,1.,1.,1.,.65,'gap'),
 'joint':(0.,1.,1.,1.,.65,'joint'),
 'orth':(0.,1.,1.,1.,.65,'orth'),
 'orth_half':(0.,1.,1.,1.,.65,'orth_half'),
 'secant':(0.,1.,1.,1.,.65,'secant'),
}
def edge_map(z,sigma):
    y=z.reshape(1,3,64,64)/2.
    diff=torch.cat((F.pad(y.diff(dim=3),(0,1,0,0)),F.pad(y.diff(dim=2),(0,0,0,1))),1)
    energy=F.avg_pool2d(diff.square().mean(1,keepdim=True),3,1,1,count_include_pad=False)
    return F.interpolate(energy/(energy+sigma**2),scale_factor=4,mode='bilinear',align_corners=False)
def finish(c,z,history,anchor=0.,gm=1.,carry=1.,time_ratio=1.,beta=.65,opq='none',cached=None):
    prev,u=history[-1]
    ts=params(c,'cm',1.).ts
    t=ts[-1].clamp(.002,80.)
    op=c.op
    s=op.singulars()
    row=lambda x:op.Vt(x)[:,:len(s)]
    lift=lambda r:op.V(op.add_zeros(r)).view_as(prev)
    q=lambda a:a-lift(row(a))
    if cached is None:
        m=op.Ut(c.y)/s
        g=(gm*t/(2*c.sd/s)).clamp(0.,1.)
        a=row(prev)
        if anchor:a=a+anchor*(op.Ut(z)/s-a)
        r=a+g*(m-a)
        if carry=='flat':carry=1.-.07*(1-edge_map(z,c.sd))
        if carry=='edge':carry=1.+.05*edge_map(z,c.sd)-.05*(1-edge_map(z,c.sd))
        h=prev+carry*(.99**.5)*t*(prev-u)/ts[2]+.1*t*c.noise[3]
        v=h+lift(r-row(h))
        x=decode(c,v,t,time_ratio-1.)
    else:x=cached
    update=op.A_pinv_add_eta(z-op.A(x),eta=0.).reshape_as(x)
    change=0.
    if opq=='flat':change=-.45*q((1-edge_map(z,c.sd))*q(x))
    elif opq=='edge':change=q((.35*edge_map(z,c.sd)-.25)*q(x))
    elif opq=='shrink':change=-.28*q(x)
    elif opq=='amplify':change=.15*q(x)
    elif opq=='last_mid':change=.3*q(prev-x)
    elif opq=='last_forward':change=.25*q(x-prev)
    elif opq=='gap':change=.2*q(history[0][0]-x)
    elif opq=='joint':change=.2*q(.5*(prev+history[0][0])-x)
    elif opq in ['orth','orth_half']:
        a=q(prev);b=q(x)
        proj=(a*b).mean()/a.square().mean().clamp_min(1e-8)
        change=(proj*a-b)*(.35 if opq=='orth' else .18)
    elif opq=='secant':
        d=x-prev
        slope=row(d)
        alpha=(slope*row(update)).mean()/slope.square().mean().clamp_min(1e-8)
        change=alpha.clamp(-.4,.4)*q(d)
    else:assert opq=='none'
    return (x+beta*update+change).clamp(-1,1),x
@torch.inference_mode()
def main():
    D.mkdir(exist_ok=True,parents=True)
    deps=[r for r in read(R/'design_v2.json')['files'] if r.endswith('.py')]+['source/explore_last.py']
    # Initial exploratory attempt stopped on a shadowed dimension in secant before any record was written.
    pin=X/'dev_lock_v2.json'
    freeze(pin,dict(utc=read(pin)['utc'] if pin.exists() else utc(),files={r:sha(ROOT/r) for r in deps},
                    tasks=cases(),grid=grid))
    token=sha(pin)
    net=make_net()
    for tag,i,s,d in cases():
        key=tagkey(tag,i,s,d)
        p=D/(key+'.json')
        if p.exists():
            assert read(p)['lock']==token
            continue
        c,ref=newcase(net,tag,i,s,devseed(tag,i,d))
        base=read(R/'bridge'/p.name)
        assert sha(ref.path)==base['sha'] and ref.seed==base['seed']
        z,tz=timed(c,lambda:lr_target(c),0,1,(1,4,64,64))
        history,tt=timed(c,lambda:bridge(c,z,mode='loop',take=(1,2),trace=True),2,0)
        runs={}
        nocache={}
        for name,args in grid.items():
            cached=nocache.get(args[:4] if len(args)>=4 else args)
            (out,x),dt=timed(c,lambda:finish(c,z,history,*args,cached=cached),int(cached is None),0)
            if name=='loop':nocache[(0.,1.,1.,1.)]=x
            runs[name]=dict(**score(ref,out),suffix=dt,used_cached=cached is not None)
            if name=='loop':assert abs(runs[name]['psnr']-base['runs']['loop_65']['psnr'])<.0001
        save(p,dict(lock=token,sha=base['sha'],seed=base['seed'],runs=runs))
        print(key,len(runs),flush=True)
if __name__=='__main__':main()
