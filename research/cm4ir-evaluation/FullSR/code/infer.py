"""Single reading A1, optionally with the frozen scalar estimator. No HR argument."""
import argparse,sys,json,os
from pathlib import Path
import torch,numpy as np
from PIL import Image
from features import evidence,vec,apply_coef
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'PaperA1/source'))
from portable_a1 import restore,Bicubic4
from restore_file import models,paths
@torch.inference_mode()
def estimate(y,sd,domain,cm,dr,seed=1234,op=None,rule='fit',*,with_base=False):
    assert sd in (.025,.05) and domain in ('bed','cat') and rule in ['none','fit','fixed','cell']
    assert y.shape==(1,3,64,64) and y.dtype==torch.float32 and torch.isfinite(y).all()
    target=[]
    def low(a):
        z=dr(a);target.append(z)
        return z
    if op is None:op=Bicubic4(y.device)
    out,history=restore(y,sd,cm,drunet=low,mode='loop',op=op,seed=seed,return_trace=True)
    assert len(history)==3 and len(target)==1
    if rule=='none':return out,0.
    x=history[-1][1]
    v=x-op.V(op.add_zeros(op.Vt(x)[:,:len(op.singulars())])).view_as(x)
    z=(2*target[0]-1).flatten(1)
    c=x+.65*op.A_pinv_add_eta(z-op.A(x),eta=0.).view_as(x)
    params=json.loads((ROOT/'coefficients.json').read_text(encoding='utf8'))['loop']
    if rule=='fit':
        power=float((v.double()/2).square().mean())
        a=apply_coef(params,vec(evidence(y,sd).tolist(),power,domain,sd))
    elif rule=='cell':a=params['cell'][domain+str(round(sd*1000))]
    else:a=.15
    fitted=((c+a*v).clamp(-1,1)+1)/2
    if with_base:return fitted,a,out
    return fitted,a
def network(domain,device,legacy=False,cm_repo=None,cm_weights=None,dpir_repo=None,dr_weights=None):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    c,w,d,h=paths(domain)
    m,g=models(cm_repo or c,cm_weights or w,dpir_repo or d,dr_weights or h,device,device=='cuda')
    if legacy:
        from functions.svd_operators import SRConv
        t=np.abs((np.arange(16)-7.5)/4)
        q=np.where(t<=1,1.5*t**3-2.5*t**2+1,-.5*t**3+2.5*t**2-4*t+2)
        k=torch.tensor(q/q.sum(),device=device,dtype=torch.float32)
        op=SRConv(k/k.sum(),3,256,device,stride=4)
    else:op=Bicubic4(device)
    return m,g,op
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observation',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--domain',choices=['cat','bed'],required=True)
    parser.add_argument('--sigma',type=float,choices=[.025,.05],required=True)
    parser.add_argument('--rule',choices=['fit','none','cell','fixed'],default='fit')
    parser.add_argument('--seed',type=int,default=1234)
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--legacy',action='store_true',help='use the SRConv repository implementation')
    for k in ('cm-repo','cm-weights','dpir-repo','dr-weights'):parser.add_argument('--'+k,type=Path)
    a=parser.parse_args()
    if a.output.exists() or a.output.suffix.lower() not in ('.npy','.png'):parser.error('Specify a new .png or .npy file')
    data=np.load(a.observation,allow_pickle=False) if a.observation.suffix.lower()=='.npy' else np.asarray(Image.open(a.observation).convert('RGB'))/255.
    if data.shape!=(64,64,3) or not np.isfinite(data).all() or np.max(abs(data))>4:parser.error('Require unit-scale HWC RGB 64x64')
    dev='cpu' if a.cpu or not torch.cuda.is_available() else 'cuda'
    cm,dr,op=network(a.domain,dev,a.legacy,a.cm_repo,a.cm_weights,a.dpir_repo,a.dr_weights)
    y=torch.tensor(data,dtype=torch.float32,device=dev).permute(2,0,1).contiguous()[None]
    out,gain=estimate(y,a.sigma,a.domain,cm,dr,a.seed,op,a.rule)
    x=out[0].permute(1,2,0).contiguous().cpu().numpy()
    assert np.isfinite(x).all() and x.shape==(256,256,3)
    with a.output.open('xb') as f:
        if a.output.suffix.lower()=='.png':Image.fromarray(np.rint(x*255).astype(np.uint8)).save(f,format='PNG')
        else:np.save(f,x,allow_pickle=False)
    print('gain',gain)
if __name__=='__main__':main()

