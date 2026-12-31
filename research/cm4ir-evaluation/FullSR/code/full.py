"""Complete both LSUN cohorts with no re-scoring of existing paired trajectories."""
from pathlib import Path
import sys,json,csv,os,hashlib,math
HOME=Path(__file__).resolve().parents[1]
P=HOME.parent/'PaperA1'
sys.path.insert(0,str(P/'source'))
from evaluate import make_net,official_delta,dp_four,make_case,set_prior,lr_target,bridge,rectify,score,project
from evaluate import read,sha,check_assets,data_maps,dirs,clock,freeze,utc,timed,torch,NS,CenterCrop,ToTensor,Image,ignore
from amplitude_test import detail
from features import vec,apply_coef,evidence
import numpy as np
import torch.nn.functional as F
OUT=HOME/'trials'
ORDER=['cat','bed']
def inventory():
    f=HOME/'design.json'
    d=read(P/'records/design_v2.json')
    assert check_assets()==d['assets']
    for folder in ('records','followup','amplitude'):
        lock=read(P/folder/('design_v2.json' if folder=='records' else 'design.json'))
        for name,h in lock['files'].items():assert sha(P/name)==h,name
    deps=['PLAN.md','calibration.json','coefficients.json','code/features.py','code/pilot.py','code/fit.py','code/full.py']
    own={name:sha(HOME/name) for name in deps}
    history={k:sha(P/k) for k in ['source/amplitude_test.py','source/explore_last.py','source/evaluate.py',
       'records/design_v2.json','followup/design.json','amplitude/design.json','analysis/lsun_coverage.csv']}
    previous={}
    for folder in ['analysis','followup','amplitude']:
        previous[folder]=read(P/folder/'integrity.json')['test_hashes']
    tab=data_maps()
    coverage=list(csv.DictReader((P/'analysis/lsun_coverage.csv').open(encoding='utf8')))
    assert len(coverage)==600
    index={(a['domain'],int(a['index'])):a for a in coverage}
    rgb=set()
    todo=[];records=[]
    for t in ORDER:
        for i in sorted(range(300),key=lambda k:(k in ignore[t],k)):
            row=index[t,i];name,h,filehash=tab[t][i]
            assert h not in rgb,(t,i)
            rgb.add(h)
            for s in (25,50):
                path=row['record'+str(s)]
                seed=72000000+100000*int(t=='cat')+100*i
                entry=dict(group=t,index=i,sigma=s,seed=seed,sha=filehash,rgb=h,keep=True)
                if path:
                    file=P/path
                    group={'first':'analysis','matched':'followup','amplitude':'amplitude'}[row['status']]
                    assert sha(file)==previous[group][file.name]
                    z=read(file)
                    assert z['seed']==seed and z['sha']==filehash and z['group']==t and z['index']==i and z['sigma']==s
                    assert {'loop','delta'}<=set(z['runs'])
                    entry.update(status=row['status'],record=path,digest=sha(file))
                else:
                    role='historic' if i in ignore[t] else 'additional'
                    entry.update(status=role,record=f'trials/{t}_{i}_{s}.json')
                    todo.append(entry)
                records.append(entry)
    assert len(records)==1200 and len(todo)==880 and sum(z['status']=='additional' for z in todo)==868
    freeze(f,dict(utc=read(f)['utc'] if f.exists() else utc(),files=own,source=history,assets=d['assets'],records=records))
    return sha(f),tab,todo
def case(net,tab,e):
    t,i,s=e['group'],e['index'],e['sigma']
    if i not in ignore[t]:return make_case(net,tab,e,s,0)
    assert t=='bed' and e['status']=='historic'
    # Six historical Bedroom positions are for descriptive coverage only.
    f=dirs[t]/tab[t][i][0]
    assert sha(f)==e['sha'] and net.domain==t
    hr=2*ToTensor()(CenterCrop(256)(Image.open(f).convert('RGB'))).unsqueeze(0).cuda()-1
    op=net.ops['sr'];clean=op.A(hr);seed=e['seed']
    def draw(x,k):return torch.randn(x.shape,generator=torch.Generator(device='cuda').manual_seed(seed+k),device='cuda')
    y=clean+2*(s/1000)*draw(clean,0)
    c=NS(net=net,op=op,k='sr',s=s,sd=s*.001,y=y,noise=[draw(hr,j) for j in range(1,5)])
    return c,NS(**vars(c),hr=hr,clean=clean,seed=seed,path=f,a=op.At(y).view_as(hr),dim=64)
def run(c,ref,e,params,token,visual=False):
    tag=e['group']
    trace={}
    def call(k,fn,m=0,l=0,high=False):
        z,dt=timed(c,fn,m,l,(1,4,256,256) if high else (1,4,64,64))
        trace[k]=dict(seconds=dt,cm=m,lr=0 if high else l,hr=l if high else 0)
        return z
    low=c.y.reshape(1,3,64,64)
    z=call('dr',lambda:lr_target(c),l=1)
    jobs={'loop':(lambda:bridge(c,z,mode='loop',weight=0.),3),'delta':(lambda:official_delta(c,tag),4)}
    names=['loop','delta']
    if (e['index']+c.s)%2:names.reverse()
    raw={k:call(k,*jobs[k]) for k in names}
    x=raw['loop']
    center=call('post',lambda:x+.65*c.op.A_pinv_add_eta(z-c.op.A(x),eta=0.).reshape_as(x))
    pred={'loop':center.clamp(-1,1),'delta':raw['delta'],'raw':x}
    pred['dp4']=call('dp4',lambda:dp_four(c),0,4,True)
    def up(y):return F.interpolate(y.view(1,3,64,64),scale_factor=4,mode='bicubic',align_corners=False).clamp(-1,1)
    pred['bicubic']=up(low);pred['lrdr']=up(z)
    moments=call('moments',lambda:evidence((low+1)/2,c.sd).tolist())
    diagnostics={};vecs={}
    for k in ['loop','delta']:
        b=center if k=='loop' else raw[k]
        v=call(k+'_q',lambda:detail(c.op,raw[k]))
        def choose():
            power=float((v.double()/2).square().mean())
            a=apply_coef(params[k],vec(moments,power,tag,c.sd))
            return power,a,(b+a*v).clamp(-1,1)
        power,adaptive,pred[k+'_adapt']=call(k+'_gain',choose)
        cell=params[k]['cell'][tag+str(c.s)]
        pred[k+'_cell']=(b+cell*v).clamp(-1,1)
        pred[k+'_fixed']=(b+.15*v).clamp(-1,1)
        vecs[k]=(b,v)
        diagnostics[k]=dict(energy=power,adaptive=adaptive,cell=cell)
    # No reference crosses the scoring boundary above.
    metrics={}
    for k,a in pred.items():
        a=a.clamp(-1,1)
        m=score(ref,a)
        r=(a-ref.hr)/2
        pr=project(c.op,'sr',r).double()
        m.update(mse=float(r.double().square().mean()),row=float(pr.square().mean()),null=float((r.double()-pr).square().mean()))
        assert abs(-10*math.log10(m['mse'])-m['psnr'])<1e-5 and abs(m['mse']-m['row']-m['null'])<5e-7
        metrics[k]=m
    for k,(b,v) in vecs.items():
        er=(b.double()-ref.hr.double())/2
        u=v.double()/2
        diagnostics[k].update(cross=float((2*er*u).mean()),before=float(er.square().mean()),
               leakage=float((c.op.A(v)/2).square().mean().sqrt()))
    art=None
    if visual:
        path=HOME/'examples'/f"{tag}_{e['index']}_{c.s}.npz"
        path.parent.mkdir(exist_ok=True,parents=True)
        def pack(a):return ((a[0].permute(1,2,0).clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
        arrays={k:pack(pred[k]) for k in ('loop','delta','loop_adapt','loop_fixed','dp4','bicubic','delta_adapt')}
        arrays['input']=pack(low);arrays['truth']=pack(ref.hr)
        np.savez_compressed(path,**arrays)
        art=sha(path)
    return dict(lock=token,group=tag,index=e['index'],sha=e['sha'],seed=ref.seed,sigma=c.s,status=e['status'],
            runs=metrics,diagnostics=diagnostics,order=names,cost=trace,moments=moments,example=art,peak=torch.cuda.max_memory_allocated())
@torch.inference_mode()
def main():
    token,tab,todo=inventory()
    print('Locked',token,len(todo),flush=True)
    params=read(HOME/'coefficients.json')
    OUT.mkdir(exist_ok=True)
    net=make_net()
    for tag in ORDER:
        tasks=[r for r in todo if r['group']==tag]
        if all((HOME/r['record']).exists() for r in tasks):
            assert all(read(HOME/r['record'])['lock']==token for r in tasks)
            continue
        set_prior(net,tag)
        pre=HOME/f'parity_{tag}.json'
        if not pre.exists():
            errors={}
            for s in [25,50]:
                e=next(r for r in read(HOME/'design.json')['records'] if r['group']==tag and r['status']=='amplitude' and r['sigma']==s)
                c,ref=case(net,tab,e)
                z=run(c,ref,e,params,token)
                old=read(P/e['record'])['runs']
                for a,b in [('loop','loop'),('delta','delta'),('loop_fixed','boost'),('delta_fixed','delta_boost')]:
                    for m in ['psnr','lpips']:
                        gap=z['runs'][a][m]-old[b][m]
                        errors[f'{s}_{a}_{m}']=gap
                        assert abs(gap)<(.0005 if m=='psnr' else .0001),(tag,s,m,gap)
            freeze(pre,dict(utc=utc(),lock=token,errors=errors))
        assert read(pre)['lock']==token
        for j,e in enumerate(tasks):
            dest=HOME/e['record']
            if dest.exists():
                assert read(dest)['lock']==token
                continue
            c,ref=case(net,tab,e)
            torch.cuda.reset_peak_memory_stats()
            item=run(c,ref,e,params,token,visual=(j<16 or (j//2)%22==0))
            tmp=dest.with_suffix('.tmp')
            tmp.write_bytes(json.dumps(item,allow_nan=False,indent=1).encode())
            os.replace(tmp,dest)
            if j%5==0 or j+1==len(tasks):print(utc(),tag,j+1,len(tasks),e['index'],c.s,flush=True)
    print('ALL COMPLETE',flush=True)
if __name__=='__main__':main()
