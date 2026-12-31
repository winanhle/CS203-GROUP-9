"""Standalone optional GPU replay from public checkouts and licensed copies of LSUN.
No dependency on the project's historical work directory. Supply paths explicitly.
"""
from infer import ROOT,network,estimate,torch,np,Image,Path,json,argparse
import hashlib,importlib.util,csv,sys
from types import SimpleNamespace
from unittest.mock import patch
def load_release(path):
    spec=importlib.util.spec_from_file_location('release',path/'functions/cm4ir_scheme.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def observation(y0,k):
    return torch.randn(y0.shape,generator=torch.Generator(device=y0.device).manual_seed(k),device=y0.device)
def cm4ir(y,s,domain,model,op,seed,src):
    ds={('cat',25):[0.,.3,0.,0.],('cat',50):[.1,.1,0.,0.],('bed',25):[0.,.5,.1,0.],('bed',50):[0.,.3,.05,.1]}
    start,gamma=(400,.7) if s==25 else (250,.2)
    x=op.A_pinv_add_eta(y,eta=0.).view(1,3,256,256)
    fields=iter([observation(x,seed+j) for j in range(1,5)])
    beta=torch.linspace(.0001,.02,1000,device=y.device,dtype=torch.float64).float()
    with patch.object(src,'tqdm',iter),patch('torch.randn_like',lambda z:next(fields)):
        z=src.cm4ir_restoration(x,model,op,y,2*s/1000,beta,.1,ds[domain,s],0,gamma,start,0,None,
                              SimpleNamespace(sampling=SimpleNamespace(T_sampling=4)))[0].to(y.device)
    return z
def evaluate(z,x,judge):
    a,b=(z+1)/2,(x+1)/2
    v=torch.softmax(-.5*(torch.arange(-5,6,device=x.device)/1.5)**2,0)
    avg=lambda a:torch.nn.functional.conv2d(a,(v[:,None]*v[None,:]).expand(3,1,11,11),groups=3)
    u,w=avg(a),avg(b)
    ss=((2*u*w+.0001)*(2*(avg(a*b)-u*w)+.0009)/((u*u+w*w+.0001)*(avg(a*a+b*b)-u*u-w*w+.0009))).mean()
    return dict(psnr=float(-10*((z-x).square().mean()/4).log10()),ssim=float(ss),lpips=float(judge(z,x)))
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','pnp-repo','cm4ir-repo','dpir-repo','cm-weights','dr-weights','vgg-home','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--domain',choices=['cat','bed'],required=True)
    p.add_argument('--subset',choices=['full','new'],default='full')
    p.add_argument('--only',nargs='*',type=int)
    p.add_argument('--sigma',type=int,choices=[25,50])
    a=p.parse_args()
    assert not a.out.exists() and a.out.suffix=='.csv' and torch.cuda.is_available()
    ck=a.vgg_home/'checkpoints/vgg16-397923af.pth'
    if not ck.is_file():raise FileNotFoundError('Provide a local PyTorch hub with the VGG16 weights')
    torch.hub.set_dir(str(a.vgg_home))
    import lpips
    judge=lpips.LPIPS(net='vgg',verbose=False).eval().cuda()
    src=load_release(a.cm4ir_repo)
    net,dr,op=network(a.domain,'cuda',True,a.pnp_repo,a.cm_weights,a.dpir_repo,a.dr_weights)
    files={}
    for f in a.data.glob('*.png'):
        files[hashlib.sha256(f.read_bytes()).hexdigest()]=f
    wanted=[r for r in json.loads((ROOT/'design.json').read_text(encoding='utf8'))['records'] if r['group']==a.domain and
         (a.subset=='full' or r['status']=='additional') and (not a.only or r['index'] in a.only) and (not a.sigma or r['sigma']==a.sigma)]
    assert wanted and all(r['sha'] in files for r in wanted),'Supply the matching PNG files for this subset'
    with a.out.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=['domain','index','sigma','method','psnr','lpips','ssim'])
        w.writeheader()
        for r in wanted:
            with Image.open(files[r['sha']]) as im:
                image=im.convert('RGB')
                dx=round((image.width-256)/2);dy=round((image.height-256)/2)
                z=np.array(image.crop((dx,dy,dx+256,dy+256)))
            assert hashlib.sha256(z.tobytes()).hexdigest()==r['rgb']
            x=torch.tensor(z,device='cuda').permute(2,0,1).contiguous()[None].float()/255*2-1
            clean=op.A(x);s=r['sigma'];seed=r['seed']
            y=clean+2*(s/1000)*observation(clean,seed)
            ref=cm4ir(y,s,a.domain,net,op,seed,src)
            raw=((y+1)/2).view(1,3,64,64)
            pred={'delta':ref}
            if a.subset=='new':
                fitted,_,base=estimate(raw,s/1000,a.domain,net,dr,seed,op,'fit',with_base=True)
                pred.update(loop=2*base-1,loop_adapt=2*fitted-1)
            else:
                pred['loop']=2*estimate(raw,s/1000,a.domain,net,dr,seed,op,'none')[0]-1
            for label,out in pred.items():
                w.writerow(dict(domain=a.domain,index=r['index'],sigma=s,method=label,**evaluate(out,x,judge)))
            f.flush()
            print(a.domain,r['index'],s,flush=True)
if __name__=='__main__':main()

