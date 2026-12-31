"""Four-call replay. Only the RHS at a specified measurement update is disturbed."""
import os,sys,math,time,itertools,hashlib,json
from pathlib import Path
from types import SimpleNamespace as NS
import torch,numpy as np
from torch.nn import functional as F
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'records'
B=Path(os.environ.get('BINOKT2',str(Path.home()/'cm4ir-local'))).resolve()
sys.path[:0]=list(map(str,[B/'research',B/'work',B/'work/deps']))
import landscape_physical as old
from prior_core import config,read,load,levels,official,sha,metrics,save,src,psnr
from torchvision.transforms import CenterCrop,ToTensor
assert old.root==B/'research'
PANEL=read(B/'research/RESULTS/landscape/noise_lock.json')['panel']
assert PANEL==dict(bed=[14,49,97,158],kod=[1,4,8,13],face=[11,19,32,43])
CELLS=list(itertools.product(['sr','blur'],[25,50],['cm','pnp']))
CAND={'cm':[1.,.8,1.2],'pnp':[1.,.5,2.]}
def cell(k,s,m):return f'{k}_{s}_{m}'
def assets():
    lock=read(B/'research/RESULTS/landscape/lock.json')
    sources=['research/landscape.py','research/landscape_noise.py','research/landscape_physical.py','research/prior_core.py',
        'work/bench-cm/functions/cm4ir_scheme.py','work/pnp-cm/pnp_cm_scheme/natural_linear_scheme.py',
        'work/pnp-cm/functions/svd_operators.py','work/pnp-cm/guided_diffusion/unet.py','work/pnp-cm/guided_diffusion/script_util.py',
        'research/external_checkpoints/cd_bedroom256_lpips.pt','work/prior_faces/celeba.pt','work/torch-hub/checkpoints/vgg16-397923af.pth',
        'work/deps/lpips/weights/v0.1/vgg.pth','work/pnp-cm/configs/lsun_bedroom_256.yml']
    sources += [f'work/pnp-cm/task_specific_args/celeba_hq_{t}_sigma_y_0.05.yml' for t in ['sr_bicubic','deblur_gauss']]
    for tag,idx in PANEL.items():
        for i in idx:sources.append(old.imgfile(tag,i).relative_to(B).as_posix())
    prev={Path(k).as_posix().split('b-i-n-o-k-t-2/')[-1]:v for k,v in {**lock['files'],**lock['data']}.items()}
    h={p:sha(B/p) for p in sources}
    for p in set(h)&set(prev):assert h[p]==prev[p],p
    assert h['work/torch-hub/checkpoints/vgg16-397923af.pth']=='397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0'
    return dict(files=h,checked_against_historical_lock=sorted(set(h)&set(prev)),repos=lock['repos'])
def setup():
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(290000)
    net=load(True)
    old.half(net)
    net.ops['blur']=old.corrected(net.ops['blur'],True)
    net.calls=[]
    net.model.register_forward_pre_hook(lambda mod,inputs: net.calls.append(len(inputs[0])))
    net.domain='bed'
    return net
def switch(net,t):
    nxt='face' if t=='face' else 'bed'
    if nxt!=net.domain:
        p=B/('work/prior_faces/celeba.pt' if nxt=='face' else 'research/external_checkpoints/cd_bedroom256_lpips.pt')
        net.model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        net.domain=nxt
def obs(net,t,i,k,s,draw):
    assert i in PANEL[t] and draw in [0,1] and s in [25,50]
    assert net.domain==('face' if t=='face' else 'bed')
    path=old.imgfile(t,i)
    hr=2*ToTensor()(CenterCrop(256)(Image.open(path).convert('RGB'))).unsqueeze(0).cuda()-1
    seed=29260000+['bed','kod','face'].index(t)*100000+i*100+draw*10
    def rand(x,j):return torch.randn(x.shape,generator=torch.Generator(device='cuda').manual_seed(seed+j),device='cuda')
    op=net.ops[k]
    clean=op.A(hr)
    sd=s/1000
    e=rand(clean,0)*(2*sd)
    y=clean+e
    noise=[rand(hr,j) for j in range(1,5)]
    return NS(net=net,hr=hr,path=path,op=op,clean=clean,y=y,e=e,a=op.At(y).view_as(hr),sd=sd,k=k,s=s,
              noise=noise,seed=seed,draw=draw,init=torch.zeros_like(hr),rand=rand(clean,5),orthseed=rand(clean,6))
def params(c,m,g):
    if m=='cm':
        i,gamma,z={('sr',25):(400,.7,0),('sr',50):(250,.2,0),('blur',25):(75,.01,3),('blur',50):(150,.05,1)}[c.k,c.s]
        return NS(ts=levels(c.net,dict(iN=i,gamma=gamma),4),zeta=z*(2*c.sd)**2,deltas=[0]*4,g=g)
    a=config(c.k)
    return NS(ts=levels(c.net,a,4),deltas=a['deltas'],lam=F.softplus(torch.linspace(*a['rhos'],4)).cuda()*g,
              mu=(torch.tensor([a['mu_0']]).repeat(4)/torch.arange(1,5)).cuda())
def decode(c,u,t,d):
    h=(1+d)*t
    sk,o,sc=src.get_scalings_for_boundary_condition(h)
    return (o*c.net.model(sc*u,(250*h.log()).expand(len(u)))+sk*u).clamp(-1,1)
def step(c,m,p,j,state,dy=None):
    """j indexes the prediction (0..3). dy affects only the update entering it."""
    op=c.op
    t=p.ts[j].clamp(.002,80.)
    y=c.y if dy is None else c.y+dy
    if m=='cm':
        if j==0:u=op.A_pinv_add_eta(y,eta=p.zeta).reshape_as(c.hr)+t*c.noise[0]
        else:
            x,prev=state
            bp=op.A_pinv_add_eta(op.A(x)-y,eta=p.zeta).reshape(-1,3,256,256)
            u=x-p.g*bp+(t*.1)*c.noise[j]+(t*(.99**.5))*((x-prev)/p.ts[j-1])
        a=decode(c,u,t,p.deltas[j])
        return (a,u),u
    x,v,X,U=state if j else (c.init,)*4
    lam=p.lam[j]
    rhs=c.a if dy is None else op.At(y).view(-1,3,256,256)
    z=op.AtA_add_eta_inv(rhs+lam*(X-U),eta=lam).reshape(-1,3,256,256)
    u=z+U+c.noise[j]*t[0]
    a=decode(c,u,t,p.deltas[j])
    b=U+(z-a)
    mu=p.mu[j]
    return (a,b,a+mu*(a-x),b+mu*(b-v)),u
def base(c,m,g):
    p=params(c,m,g);states=[];inputs=[];state=None
    for j in range(4):
        state,u=step(c,m,p,j,state)
        states.append(state); inputs.append(u)
    return p,states,inputs
def native(c,m):
    return old.cmcall(c) if m=='cm' else official(c,config(c.k),4)
def clock():
    torch.cuda.synchronize()
    return time.perf_counter()
def freeze(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with path.open('x',encoding='utf8') as f:json.dump(obj,f,allow_nan=False,indent=1)
    assert read(path)==json.loads(json.dumps(obj)),f'Changed inputs at {path}'
def project(op,k,x):
    if k=='blur':return x
    return op.A_pinv_add_eta(op.A(x),eta=0.).reshape_as(x)

