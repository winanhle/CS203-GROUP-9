"""Local, optional end-to-end check with two modes and one previously scored LSUN observation.
Requires the trusted original repos and checkpoints. No reference tensor is passed to the CLI.
"""
import sys,hashlib,json,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
import restore_file
P=Path(__file__).resolve().parents[1]
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    repo,model,dpir,dr=restore_file.paths('bed')
    sys.path.insert(0,str(repo))
    from functions.svd_operators import SRConv
    k=np.abs((np.arange(16)-7.5)/4)
    k=np.where(k<=1,1.5*k**3-2.5*k**2+1,-.5*k**3+2.5*k**2-4*k+2)
    k=torch.tensor(k/k.sum(),device='cuda',dtype=torch.float)
    op=SRConv(k/k.sum(),3,256,'cuda',stride=4)
    case='bed_138_50_0'
    record=json.loads((P/'followup/matched'/f'{case}.json').read_text(encoding='utf8'))
    f=repo.parent/'bedroom-full/bedroom_0000138.png'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==record['sha']
    raw=np.array(Image.open(f).convert('RGB'))
    assert raw.shape==(256,256,3)
    gt=(torch.tensor(raw).permute(2,0,1).contiguous().float()/255)[None].cuda()
    y=op.A(gt*2-1)
    seed=record['seed']
    noisy=y+.10*torch.randn(y.shape,generator=torch.Generator(device='cuda').manual_seed(seed),device='cuda')
    results=dict(sample=case,seed=seed,sigma=.05)
    with tempfile.TemporaryDirectory(prefix='A1_cli_') as td:
        low=Path(td)/'input.npy'
        np.save(low,((noisy+1)/2).reshape(3,64,64).permute(1,2,0).cpu().numpy(),allow_pickle=False)
        for mode in ['plain3','local']:
            out=Path(td)/(mode+'.npy')
            args=['restore_file.py',str(low),str(out),'--domain','bed','--sigma','0.05','--mode',mode,
                    '--seed',str(seed),'--legacy-operator']
            with patch.object(sys,'argv',args):
                restore_file.main()
            x=np.load(out,allow_pickle=False)
            assert x.shape==(256,256,3) and x.min()>=0 and x.max()<=1
            score=float(-10*np.log10(np.mean((x-raw.astype(np.float64)/255)**2)))
            target=record['runs'][mode]['psnr']
            results[mode]=dict(psnr=score,benchmark=target,difference=score-target)
            print(mode,results[mode],flush=True)
    (P/'analysis/cli_smoke.json').write_text(json.dumps(results,indent=1,allow_nan=False),encoding='utf8')
if __name__=='__main__':main()
