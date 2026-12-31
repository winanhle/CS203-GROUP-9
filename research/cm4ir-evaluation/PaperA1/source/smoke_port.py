"""Local, post-evaluation GPU check of the portable entry point on ONE cached LSUN case."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
import torch
from restore_file import models,paths
from portable_a1 import restore,Bicubic4

P=Path(__file__).resolve().parents[1]
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    repo,model,dpir,dr=paths('bed')
    key='bed_113_25_0'
    record=json.loads((P/'records/test'/(key+'.json')).read_text(encoding='utf8'))
    f=repo.parent/'bedroom-full/bedroom_0000113.png'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==record['sha']
    im=np.array(Image.open(f).convert('RGB'))
    assert im.shape==(256,256,3)
    x=2*(torch.from_numpy(im).permute(2,0,1).contiguous().float()/255)[None].cuda()-1
    network,drunet=models(repo,model,dpir,dr,'cuda',True)
    from functions.svd_operators import SRConv
    t=np.abs((np.arange(16)-7.5)/4)
    k=np.where(t<=1,1.5*t**3-2.5*t**2+1,-.5*t**3+2.5*t**2-4*t+2)
    k=torch.tensor(k/k.sum(),device='cuda',dtype=torch.float)
    op=SRConv(k/k.sum(),3,256,'cuda',stride=4)
    seed=record['seed']
    clean=op.A(x)
    obs=clean+.05*torch.randn(clean.shape,generator=torch.Generator(device='cuda').manual_seed(seed),device='cuda')
    y=((obs+1)/2).reshape(1,3,64,64)
    archived=(torch.load(P.parent/'A-temporary'/key/'eval_loop.pt',map_location='cuda',weights_only=True)+1)/2
    rms=lambda u:float(u.square().mean().sqrt())
    psnr=lambda u:float(-10*torch.log10((u-(x+1)/2).square().mean()))
    assert abs(psnr(archived)-record['runs']['loop']['psnr'])<1.e-5
    thin=Bicubic4('cuda')
    results=dict(sample=key,method='loop',archived_psnr=psnr(archived),sigma=.025,
                 forward_operator_rms=rms((thin.A(x)-clean)/2),
                 pinv_operator_rms=rms((thin.A_pinv_add_eta(obs,0.)-op.A_pinv_add_eta(obs,0.))/2))
    for name,operator in [('legacy',op),('thin',thin)]:
        pred=restore(y,.025,network,drunet=drunet,mode='loop',seed=seed,op=operator)
        vals=dict(psnr=psnr(pred),delta_db=psnr(pred)-psnr(archived),output_rms=rms(pred-archived))
        assert pred.shape==archived.shape and torch.isfinite(pred).all()
        results[name]=vals
        print(name,vals,flush=True)
    print(results)
    (P/'analysis/portable_smoke.json').write_text(json.dumps(results,indent=1,allow_nan=False),encoding='utf8')
if __name__=='__main__':main()
