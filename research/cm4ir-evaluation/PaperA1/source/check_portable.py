"""CPU checks using vector probes and shape-preserving stand-ins, never benchmark data."""
import torch
from portable_a1 import restore,Bicubic4,levels
from solver import split_restore
from post_detail import after

def check():
    torch.manual_seed(703)
    torch.set_num_threads(2)
    op=Bicubic4()
    s=op.singulars()
    x=torch.randn(1,3,256,256)
    test=.5+.03*x
    new=after(test,op)
    assert op.A(new-test).abs().max()<2.e-6
    assert (new-test).abs().max()>1.e-4
    assert (after(torch.full_like(test,.55),op)-.55).abs().max()<1e-6
    y=op.A(x).view(1,3,64,64)
    assert torch.allclose(op.A(op.A_pinv_add_eta(y).view_as(x)),y.flatten(1),atol=2e-6,rtol=1e-5)
    idx=torch.arange(-6,262)
    idx=torch.where(idx<0,-idx-1,torch.where(idx>=256,511-idx,idx))
    v=(torch.arange(16)-7.5).abs()/4
    w=torch.where(v<=1,1.5*v**3-2.5*v**2+1,-.5*v**3+2.5*v**2-4*v+2)
    w=w/w.sum()
    direct=torch.nn.functional.conv2d(x.index_select(-1,idx).index_select(-2,idx),
            torch.outer(w,w).expand(3,1,16,16),stride=4,groups=3)
    assert (direct-y).abs().max()<2.e-6
    y=(y+1)/2
    v=2*y-1
    fields=[torch.randn_like(x) for j in range(4)]
    for sd in [.025,.05]:
        ts=levels(sd,'cpu')
        assert abs(float(ts[-1])-(.2380589 if sd==.025 else .3218317))<1e-5
        count=[]
        def den(f,u,t,i):
            count.append('cm')
            return (u/(1+t)).tanh()
        def dr(z):
            assert z.shape==(1,4,64,64)
            count.append('dr')
            return .8*z[:,:3]+.1
        for mode in ['native','split','loop','pre','plain3','common','local','boost']:
            count.clear()
            o,h=restore(y,sd,None,op=op,fields=fields,decode=den,drunet=dr,mode=mode,return_trace=True)
            hybrid=mode not in ('native','split')
            assert count==(['dr']+['cm']*3 if hybrid else ['cm']*4)
            assert o.isfinite().all() and o.shape==x.shape and o.min()>=0 and o.max()<=1
            if mode=='split':
                ref=split_restore(v.flatten(1),op,2*sd,ts,fields,lambda u,t,i:(u/(1+t)).tanh())
                assert (ref-(2*o-1)).abs().max()<2e-6
            if mode in ('loop','split','common','local'):
                meas=op.Ut(v)/s
                for j,(u,z) in enumerate(h):
                    t=ts[j+int(hybrid)]
                    if j:
                        prev=op.Vt(h[j-1][1])
                        g=(t/(2*sd/s).mean()).clamp(max=1) if mode=='common' else (s*t/(2*sd)).clamp(max=1)
                        a=prev+g*(meas-prev)
                    else:a=meas
                    assert (op.Vt(u)-a).abs().max()<2e-5
            if mode=='loop':
                trail=[(a.clone(),b.clone()) for a,b in h]
                v0=o.clone()
            elif mode=='local':
                assert all(torch.equal(h[j][0],trail[j][0]) for j in range(3))
                assert (v0-o).abs().max()>1.e-6
            elif mode=='plain3':
                assert torch.allclose(h[0][0],op.A_pinv_add_eta(v).view_as(x)+ts[1]*fields[1])
            elif mode=='boost':
                last=trail[-1][1]
                z=(2*(.8*y+.1)-1).flatten(1)
                ref=last+.65*op.A_pinv_add_eta(z-op.A(last)).view_as(last)
                q=last-op.A_pinv_add_eta(op.A(last)).view_as(last)
                assert op.A(q).abs().max()<2.e-6
                assert (ref.add(.15*q).clamp(-1,1)-(2*o-1)).abs().max()<2.e-6
    print('CPU portable checks passed for both schedules and eight modes.')
if __name__=='__main__':check()
