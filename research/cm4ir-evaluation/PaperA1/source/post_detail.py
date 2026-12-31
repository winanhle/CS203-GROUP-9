"""Apply the AFTER variant to an existing 256x256 RGB NPY restoration. No weights needed.
Valid only for the exact bicubic x4 measurement model. Uses the portable thin SVD on CPU.
The input should contain the clipped restoration on the unit scale. Do not apply twice.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from portable_a1 import Bicubic4

@torch.inference_mode()
def after(x,op=None):
    """x is one floating-point 1x3x256x256 RGB tensor in [0,1]."""
    if x.shape!=(1,3,256,256) or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('Expected one clipped RGB image with values in the unit interval')
    op=Bicubic4(x.device,x.dtype) if op is None else op
    v=2*x-1
    a=op.Vt(v)[:,:op.singulars().numel()]
    q=v-op.V(op.add_zeros(a)).view_as(v)
    return ((v+.15*q).clamp(-1,1)+1)/2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    if any(a.suffix.lower()!='.npy' for a in [args.input,args.output]) or args.output.exists():
        p.error('Use an existing .npy input and an unused .npy output path.')
    torch.set_num_threads(2)
    arr=np.load(args.input,allow_pickle=False)
    if arr.shape!=(256,256,3) or arr.dtype.kind!='f':p.error('Expected HWC floats in [0,1].')
    y=after(torch.tensor(arr,dtype=torch.float32).permute(2,0,1).contiguous()[None])
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('xb') as f:np.save(f,y[0].permute(1,2,0).contiguous().numpy(),allow_pickle=False)
    print('Adjusted detail without a network call.')
if __name__=='__main__':main()
