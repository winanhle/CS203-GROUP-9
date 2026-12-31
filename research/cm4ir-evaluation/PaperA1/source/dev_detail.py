"""Estimate the sensitivity to detail interpolation and norm control on the same development data."""
from evaluate import *
from detail import update
X=ROOT/'followup'
D=X/'details'
@torch.inference_mode()
def main():
    D.mkdir(exist_ok=True,parents=True)
    combinations=[(a,b,k) for a,b in [(.15,0.),(.3,0.),(.45,0.),(.3,.05),(.3,.10),(.15,.10),(.45,.10),(.2,.05),(.1,.15),(.35,.15),(.3,-.05),(.5,.2)] for k in ('free','norm','local','high')]
    pin=X/'detail_lock.json'
    files=['source/detail.py','source/dev_detail.py','followup/dev_lock_v2.json','followup/exploration.json']
    freeze(pin,dict(utc=read(pin)['utc'] if pin.exists() else utc(),files={f:sha(ROOT/f) for f in files},
                    combinations=combinations,tasks=cases()))
    token=sha(pin)
    net=make_net()
    for tag,i,s,d in cases():
        f=D/(tagkey(tag,i,s,d)+'.json')
        if f.exists():
            assert read(f)['lock']==token
            continue
        c,ref=newcase(net,tag,i,s,devseed(tag,i,d))
        z,t0=timed(c,lambda:lr_target(c),0,1,(1,4,64,64))
        hist,t=timed(c,lambda:bridge(c,z,mode='loop',trace=True),3,0)
        states=[a[0] for a in hist]
        x=rectify(c,states[-1],z,.65)
        base=read(R/'bridge'/f.name)
        assert sha(ref.path)==base['sha'] and ref.seed==base['seed']
        assert abs(score(ref,x)['psnr']-base['runs']['loop_65']['psnr'])<.0001
        scores=[]
        for a,b,k in combinations:
            out=update(c.op,states,z,a,b,k)
            scores.append(score(ref,out))
        save(f,dict(lock=token,sha=base['sha'],seed=base['seed'],runs=scores))
        print(f.name,'all coefficients scored',flush=True)
if __name__=='__main__':main()
