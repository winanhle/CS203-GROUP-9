"""An additional LSUN panel drawn after A1 to compare equal priors and the same call sizes."""
from evaluate import *
from controls import truncated, common_gain, measured_feedback
from explore_last import finish,grid
from detail import update
X=ROOT/'followup'
F=X/'matched'
FLAGS=X/'release'
TAGS=('bed','cat')
N=32
def lock_test():
    config=read(X/'plan.json')
    assert config['n_per_domain']==N
    token_path=X/'design.json'
    d1=read(R/'design_v2.json')
    assert check_assets()==d1['assets']
    for k,h in d1['files'].items():assert sha(ROOT/k)==h
    files=['source/'+k for k in ['controls.py','explore_last.py','profile_dev.py','lsun_test.py']]+[
        'followup/'+k for k in ['dev_lock_v2.json','exploration.json','plan.json','PROTOCOL.md']]+[
        'records/design_v2.json','records/panel.json','analysis/primary.json','analysis/integrity.json']
    files+=['followup/development/'+f.name for f in sorted((X/'development').glob('*.json'))]
    files+=['source/detail.py','source/dev_detail.py','source/profile_detail.py',
            'followup/details.csv','followup/detail_lock.json']
    files+=['followup/details/'+f.name for f in sorted((X/'details').glob('*.json'))]
    v=read(R/'panel.json')
    banned={t:sorted(set(ignore[t])|set(r['index'] for r in v['review'] if r['group']==t)) for t in TAGS}
    orders={t:sorted(set(range(300))-set(banned[t]),key=lambda i:hash_bytes(f'paired-lsun-30-{t}-{i}'.encode())) for t in TAGS}
    freeze(token_path,dict(utc=read(token_path)['utc'] if token_path.exists() else utc(),config=config,banned=banned,
                           files={f:sha(ROOT/f) for f in files},order=orders))
    return sha(token_path),orders,config
def make_panel(tab,token,orders):
    file=X/'panel.json'
    if file.exists():
        panel=read(file)
        assert panel['token']==token
        return panel
    # Screen against earlier LSUN, released development samples, and all previously accessed face images.
    existing=[]
    for t in ('bed','face','cat'):
        ids=set(ignore[t])|set(read(R/'panel.json')['accepted'][t])
        for i in sorted(ids):
            name,r,h=tab[t][i]
            rgb,fp=fingerprint(dirs[t]/name)
            assert r==rgb
            existing.append((rgb,fp))
    existing.extend(fingerprint(old.imgfile('kod',i)) for i in old.groups['kod'])
    review=[];accepted={}
    for t in TAGS:
        accepted[t]=[]
        for i in orders[t]:
            name,r,h=tab[t][i]
            flag=FLAGS/f'{t}_{i}.json'
            freeze(flag,dict(utc=read(flag)['utc'] if flag.exists() else utc(),token=token,group=t,index=i,rgb=r))
            p=dirs[t]/name
            rgb,fp=fingerprint(p)
            assert rgb==r and sha(p)==h
            dist=min((a^fp).bit_count() for _,a in existing)
            ok=dist>6 and all(b!=rgb for b,_ in existing)
            review.append(dict(group=t,index=i,sha=h,flag=sha(flag),rgb=r,dist=dist,keep=ok))
            if ok:
                existing.append((rgb,fp))
                accepted[t].append(i)
            if len(accepted[t])==N:break
        assert len(accepted[t])==N
    tasks=[[t,i,s,0] for t in TAGS for i in accepted[t] for s in (25,50)]
    freeze(file,dict(token=token,utc=utc(),review=review,accepted=accepted,tasks=tasks))
    return read(file)
def evaluate_case(c,ref,tag,i,token,config):
    result={}
    def put(name,v):
        z=score(ref,v)
        e=(v.clamp(-1,1)-ref.hr)/2.
        p=project(c.op,'sr',e)
        z.update(mse=float(e.double().square().mean()),row=float(p.double().square().mean()),
                 null=float((e.double()-p.double()).square().mean()))
        assert abs(z['row']+z['null']-z['mse'])<5.e-7
        result[name]=z
    costs={}
    def cost(k,fn,m=0,lr=0):
        v,t=timed(c,fn,m,lr,(1,4,64,64) if lr else ())
        costs[k]=dict(cm=m,lr=lr,seconds=t)
        return v
    z=cost('lr',lambda:lr_target(c),lr=1)
    def post(name,v):
        put(name+'_raw',v)
        out=cost('post_'+name,lambda:rectify(c,v,z,.65))
        put(name,out)
        return out
    def native4():
        v=cost('native',lambda:plain(c),4)
        put('native',v)
        put('native_post',cost('post_native',lambda:rectify(c,v,z,.65)))
    def delta4():
        v=cost('delta',lambda:official_delta(c,tag),4)
        put('delta',v)
        put('delta_post',cost('post_delta',lambda:rectify(c,v,z,.65)))
    def plain3():
        post('plain3',cost('plain3',lambda:truncated(c),3))
    def alg():
        nonlocal hist,output
        hist=cost('loop',lambda:bridge(c,z,mode='loop',trace=True),3)
        output=post('loop',hist[-1][0])
    hist=output=None
    seq=['native','delta','plain3','loop']
    random.Random(ref.seed+23*c.s).shuffle(seq)
    for k in seq:
        {'native':native4,'delta':delta4,'plain3':plain3,'loop':alg}[k]()
    for k,w in (('feedback',1),('flipped',-1)):
        post(k,cost(k,lambda:measured_feedback(c,hist,w),1))
    post('common',cost('common',lambda:common_gain(c,hist),1 if c.s==25 else 2))
    for k in config['variants']:
        args=grid[k]
        reuse=args[:4]==(0.,1.,1.,1.)
        corrected,x=cost(k,lambda:finish(c,z,hist[:2],*args,cached=hist[2][0] if reuse else None),int(not reuse))
        put(k,corrected)
    for k,(a,b,rule) in config['detail'].items():
        variant=cost(k,lambda:update(c.op,[q[0] for q in hist],z,a,b,rule))
        put(k,variant)
    diagnostic=diagnose(ref,hist[-1][0],z)
    return dict(lock=token,group=tag,index=i,sigma=c.s,seed=ref.seed,sha=sha(ref.path),sequence=seq,
                runs=result,costs=costs,loop_certificate=diagnostic,peak_bytes=torch.cuda.max_memory_allocated())
@torch.inference_mode()
def main():
    token,orders,config=lock_test()
    print('Design',token,flush=True)
    tab=data_maps()
    net=make_net()
    # One development input for implementation checks. No extra test candidates selected here.
    parity_file=X/'parity.json'
    if not parity_file.exists():
        tests={}
        for s in [25,50]:
            c,ref=newcase(net,'bed',14,s,devseed('bed',14))
            record=evaluate_case(c,ref,'bed',14,token,config)
            dev=read(X/'development'/f'bed_14_{s}_0.json')['runs']
            tests[s]={k:record['runs'][k]['psnr']-dev[k]['psnr'] for k in ['loop']+config['variants']}
            old_scores=read(X/'details'/f'bed_14_{s}_0.json')['runs']
            codes=read(X/'detail_lock.json')['combinations']
            for name,args in config['detail'].items():
                tests[s][name]=record['runs'][name]['psnr']-old_scores[codes.index(args)]['psnr']
            assert all(abs(v)<.0001 for v in tests[s].values()),tests
        freeze(parity_file,dict(lock=token,dev_offsets=tests,utc=utc()))
    assert read(parity_file)['lock']==token
    panel=make_panel(tab,token,orders)
    token=sha(X/'panel.json')
    entries={(v['group'],v['index']):v for v in panel['review'] if v['keep']}
    print('Panel',token,len(panel['tasks']),flush=True)
    F.mkdir(exist_ok=True,parents=True)
    for j,(t,i,s,d) in enumerate(panel['tasks']):
        f=F/(tagkey(t,i,s,d)+'.json')
        if f.exists():
            assert read(f)['lock']==token
            continue
        set_prior(net,t)
        c,ref=make_case(net,tab,entries[t,i],s,d)
        torch.cuda.reset_peak_memory_stats()
        z=evaluate_case(c,ref,t,i,token,config)
        save(f,z)
        print(j+1,t,i,s,'stored',flush=True)
    print('Matched panel complete',flush=True)
if __name__=='__main__':main()
