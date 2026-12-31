from core import *
import platform
def spatial(x,k):
    # Independent spatial action. SR matches the edge-inclusive mirror in SRConv.
    if k=='sr':
        def w(t):
            t=abs(t)
            if t<=1: return (1.5*t-2.5)*t*t+1
            if t<2:return ((-.5*t+2.5)*t-4)*t+2
            return 0.
        taps=[w((i-7.5)/4) for i in range(16)]
        a=torch.arange(-6,262,device=x.device)
        idx=torch.where(a<0,-a-1,torch.where(a>=256,511-a,a))
        x=x.index_select(-1,idx).index_select(-2,idx)
        stride,pad=4,0
    else:
        taps=[math.exp(-i*i/200.) for i in range(-2,3)]
        stride,pad=1,2
    v=torch.tensor(taps,dtype=x.dtype,device=x.device);v=v/v.sum()
    return F.conv2d(x,torch.outer(v,v).expand(3,1,-1,-1),stride=stride,padding=pad,groups=3).flatten(1)
def check_ops(net):
    report={}
    for k in ('sr','blur'):
        op=net.ops[k]
        g=torch.Generator(device='cuda').manual_seed(301)
        x=torch.randn((5,3,256,256),generator=g,device='cuda')
        x[1:]=0
        for n,(i,j) in enumerate([(0,0),(255,254),(128,128),(0,255)]):x[1+n,n%3,i,j]=1
        actual=op.A(x)
        ref=spatial(x.double(),k)
        y=torch.randn(actual.shape,generator=g,device='cuda')
        at=op.At(y).reshape_as(x)
        raw=(actual.double()*y).sum(1)
        adj=(x.double()*at).flatten(1).sum(1)
        err=(actual-ref).norm(dim=1)/ref.norm(dim=1)
        adjerr=((raw-adj).abs()/(actual.norm(dim=1)*y.norm(dim=1))).max().item()
        v=project(op,k,x)
        rel=lambda a,b:float((a-b).norm()/b.norm())
        idemp=rel(project(op,k,v),v)
        null=float(op.A(x-v).norm()/actual.norm())
        a=op.singulars()
        rowrank=int((a>0).sum())
        rec=dict(forward_relative=err.tolist(),adjoint_normalized_max=adjerr,min_sv=float(a.min()),max_sv=float(a.max()),rank=rowrank,nullity=x[0].numel()-rowrank,idempotence=idemp,unseen_relative=null)
        print(k,rec,flush=True)
        assert rowrank==actual.shape[1] and float(err.max())<3e-5 and adjerr<2e-6 and max(idemp,null)<3e-5
        report[k]=rec
    return report
@torch.inference_mode()
def main():
    h=assets()
    print('Verified model files. Creating runtime.',flush=True)
    net=setup()
    ops=check_ops(net)
    freeze(R/'environment.json',dict(assets=h,panel=PANEL,candidates=CAND,python=platform.python_version(),torch=str(torch.__version__),numpy=str(np.__version__),cuda=str(torch.version.cuda),device=torch.cuda.get_device_name(),core=sha(Path(__file__).with_name('core.py')),preflight=sha(Path(__file__))))
    save(R/'operators.json',ops)
    scores={}; tests={}
    for t,idx in PANEL.items():
        switch(net,t)
        for k,s,m in CELLS:
            i=idx[0]
            c=obs(net,t,i,k,s,0)
            name=t+'_'+cell(k,s,m)
            dst=R/'tune'/f'{name}.json'
            dst.parent.mkdir(exist_ok=True)
            if dst.exists():
                row=read(dst)
            else:
                row={'id':f'{t}{i}','scores':[]}
                for gain in CAND[m]:
                    st=clock(); j=len(net.calls)
                    p,states,inputs=base(c,m,gain)
                    dt=clock()-st
                    assert net.calls[j:]==[1]*4
                    x=states[-1][0]
                    if gain==1:
                        ref=native(c,m)
                        assert net.calls[j:]==[1]*8
                        rms=float((x-ref).square().mean().sqrt()/2)
                        dv=abs(psnr(x,c)-psnr(ref,c))
                        row['official_check']=dict(rms=rms,abs_psnr=dv)
                        if rms>1e-5 or dv>.001:raise RuntimeError((name,rms,dv))
                    row['scores'].append(dict(scalar=gain,psnr=psnr(x,c),seconds=dt,nfe=4))
                save(dst,row)
            tests[name]=row['official_check']
            scores.setdefault(cell(k,s,m),[]).append([v['psnr'] for v in row['scores']])
            print(name,tests[name],flush=True)
    pick={}
    for k,s,m in CELLS:
        name=cell(k,s,m)
        z=np.mean(scores[name],axis=0)
        pick[name]=dict(scalar=CAND[m][int(z.argmax())],mean_psnr=z.tolist(),grid=CAND[m])
    freeze(R/'selection.json',dict(picks=pick,n_tune=3,native_parity=tests,criterion='Max mean PSNR on one per domain. First entry wins exact ties.',tune_hashes={f.name:sha(f) for f in sorted((R/'tune').glob('*.json'))}))
    print('Tuning complete',pick,flush=True)
if __name__=='__main__':main()

