"""Selection for A1. Only release() may access new face images. No filenames from the manifest enter output paths."""
from trial import *
from scipy.fft import dctn
import os
from PIL import Image
W=B/'work'
CAT=Path(os.environ.get('CM_CAT',str(Path.home()/'cm4ir-local'/'cat-checkpoint.pt')))
WEIGHTS={'cat':'e56343f9fce32260396578734e480c2752a45c517920e8a4f20cf7f79ea9333f',
         'dr':'479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4'}
dirs={'bed':W/'bedroom-full','cat':W/'sc203-cat300','face':W/'prior_faces'}
manifest={t:dirs[t]/'manifest.json' for t in dirs}
ignore={'bed':set(old.groups['bed']),'cat':set(),'face':set(range(86))|set(SEEN)}
assert len(ignore['face'])==118 and len(ignore['bed'])==6
def hash_bytes(x):return hashlib.sha256(x).hexdigest()
def data_maps():
    tables={'face':{i:(r['name'],r['rgb'],None) for i,r in enumerate(meta())}}
    for tag in ['bed','cat']:
        rows=read(manifest[tag])['files']
        tables[tag]={int(Path(r['name']).stem.split('_')[-1]):(r['name'],r['rgb_sha256'],r['file_sha256']) for r in rows}
    for tag,m in tables.items():
        assert set(m)==set(range(300)) and len({v[1] for v in m.values()})==300
        assert all(Path(n).name==n for n,r,h in m.values())
        assert {p.name for p in dirs[tag].glob('*.png')} >= {n for n,r,h in m.values()}
    return tables
def check_assets():
    assert assets()==read(ROOT/'reuse/environment.json')['assets']
    assert sha(CAT)==WEIGHTS['cat'] and sha(old.dp/'model_zoo/drunet_color.pth')==WEIGHTS['dr']
    return dict(weights=WEIGHTS,manifests={t:sha(f) for t,f in manifest.items()},
                more={f.name:sha(f) for f in [old.dp/'models/network_unet.py',old.dp/'utils/utils_pnp.py',old.cmfile]})
def order(t):
    return sorted(set(range(300))-ignore[t],key=lambda i:hash_bytes(f'paperA1-transfer-{t}-{i}'.encode()))
def fingerprint(p):
    im=CenterCrop(256)(Image.open(p).convert('RGB'))
    h=hash_bytes(im.tobytes())
    a=np.array(im.convert('L').resize((32,32),Image.Resampling.BILINEAR),dtype=float)
    z=dctn(a,norm='ortho')[:8,:8].ravel()[1:]
    return h,int(''.join(str(int(u)) for u in (z>np.median(z))),2)
def release(token,tables,sizes):
    out=R/'panel.json'
    if out.exists():
        l=read(out);assert l['token']==token
        return l
    existing=[]
    for t in ['face','bed']:
        for i in sorted(ignore[t]):
            name,r,h=tables[t][i]
            rgb,fp=fingerprint(dirs[t]/name)
            assert rgb==r
            existing.append((rgb,fp))
    existing.extend(fingerprint(old.imgfile('kod',i)) for i in old.groups['kod'])
    accepted={};review=[]
    for t in ['bed','cat','face']:
        accepted[t]=[]
        for i in order(t):
            name,r,h=tables[t][i]
            flag=R/'release'/f'{t}_{i}.json'
            freeze(flag,dict(utc=read(flag)['utc'] if flag.exists() else utc(),token=token,tag=t,index=i,rgb=r))
            p=dirs[t]/name
            rgb,fp=fingerprint(p)
            assert r==rgb
            digest=sha(p)
            assert h is None or digest==h
            d=min((fp^v[1]).bit_count() for v in existing)
            ok=all(v[0]!=rgb for v in existing) and d>6
            review.append(dict(group=t,index=i,rgb=rgb,sha=digest,keep=ok,dist=d,flag=sha(flag)))
            if ok:
                accepted[t].append(i)
                existing.append((rgb,fp))
            if len(accepted[t])==sizes[t]:break
        assert len(accepted[t])==sizes[t]
    todo=[[t,i,s,d] for t in ['bed','cat','face'] for k,i in enumerate(accepted[t]) for s in (25,50)
          for d in range(1+int(k<2 and s==50))]
    freeze(out,dict(token=token,utc=utc(),accepted=accepted,review=review,tasks=todo))
    return read(out)
def set_prior(net,t):
    if t==net.domain:return
    if t=='cat':
        net.model.load_state_dict(torch.load(CAT,map_location='cpu',weights_only=True))
        net.domain='cat'
    else:switch(net,t)
def make_case(net,tab,entry,s,d):
    tag=entry['group'];i=entry['index']
    assert entry['keep'] and i not in ignore[tag]
    path=dirs[tag]/tab[tag][i][0]
    assert sha(path)==entry['sha'] and tag==net.domain
    hr=2*ToTensor()(CenterCrop(256)(Image.open(path).convert('RGB'))).unsqueeze(0).cuda()-1
    seed=72000000+['bed','cat','face'].index(tag)*100000+i*100+10*d
    def rand(x,j):return torch.randn(x.shape,generator=torch.Generator(device='cuda').manual_seed(seed+j),device='cuda')
    op=net.ops['sr']
    clean=op.A(hr)
    y=clean+2*(s/1000)*rand(clean,0)
    noise=[rand(hr,j) for j in range(1,5)]
    c=NS(net=net,op=op,k='sr',s=s,sd=s*.001,y=y,noise=noise)
    ref=NS(**vars(c),hr=hr,clean=clean,seed=seed,path=path,a=op.At(y).view_as(hr),dim=64)
    return c,ref
if __name__=='__main__':
    a=data_maps()
    print('Manifest and file presence check',[(t,len(m)) for t,m in a.items()])
    print('Existing data:',len(SEEN)+86,'previous face images. No new image read.')
    print(check_assets())

