"""Minimal model loader and CLI for the portable restoration function.

Use only trusted local code checkouts. No automatic downloads, training or clean image are required.
"""
from pathlib import Path
import argparse
import os
import sys
import numpy as np
from PIL import Image
import torch
from portable_a1 import restore,Bicubic4
def models(cm_repo,cm_weights,dpir,dr_weights,device,half):
    sys.path.insert(0,str(cm_repo.resolve()))
    from guided_diffusion.script_util import create_model
    model=create_model(image_size=256,in_channels=3,model_channels=256,out_channels=3,
        num_res_blocks=2,attention_resolutions=[32,16,8],dropout=0.,
        channel_mult=[1,1,2,2,4,4],use_fp16=False,num_heads=4,num_head_channels=64,
        num_heads_upsample=-1,use_scale_shift_norm=False,resblock_updown=True,
        use_new_attention_order=False,class_cond=False)
    model.load_state_dict(torch.load(cm_weights,map_location='cpu',weights_only=True))
    model.eval().to(device)
    if half:
        model.convert_to_fp16()
        model.dtype=torch.float16
        for module in model.modules():
            if module.__class__.__name__=='AttentionBlock':
                module.proj_out.register_forward_pre_hook(lambda m,v:(v[0].to(m.weight.dtype),))
    dr=None
    if dpir is not None:
        sys.path.insert(0,str(dpir.resolve()))
        from models.network_unet import UNetRes
        dr=UNetRes(in_nc=4,out_nc=3,nc=[64,128,256,512],nb=4,act_mode='R',downsample_mode='strideconv',upsample_mode='convtranspose')
        dr.load_state_dict(torch.load(dr_weights,map_location='cpu',weights_only=True))
        dr.eval().to(device)
    return model,dr

def paths(domain):
    b=Path(os.environ.get('BINOKT2',str(Path.home()/'cm4ir-local')))
    home=b/'work'
    weights={'bed':b/'research/external_checkpoints/cd_bedroom256_lpips.pt','face':home/'prior_faces/celeba.pt',
             'cat':Path(os.environ.get('CM_CAT',str(Path.home()/'cm4ir-local'/'cat-checkpoint.pt')))}
    return home/'pnp-cm',weights[domain],home/'bench-dpir',home/'bench-dpir/model_zoo/drunet_color.pth'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path,help='64x64 RGB in .npy (HWC floats on unit scale) or a lossless image')
    p.add_argument('output',type=Path,help='New filename, .npy or .png')
    p.add_argument('--sigma',type=float,choices=(.025,.050),required=True)
    p.add_argument('--domain',choices=('bed','cat','face'),default='bed')
    p.add_argument('--mode',choices=('loop','split','pre','native','plain3','common','local','boost'),default='loop')
    p.add_argument('--seed',type=int,default=1234,help='Noise fields use seed+1 through seed+4')
    p.add_argument('--cm-repo',type=Path,help='Checked out PnP-CM repository')
    p.add_argument('--cm-weights',type=Path)
    p.add_argument('--dpir-repo',type=Path)
    p.add_argument('--dr-weights',type=Path)
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--full-precision',action='store_true')
    p.add_argument('--legacy-operator',action='store_true',help='Match the benchmark SVD path from PnP-CM')
    args=p.parse_args()
    if args.output.exists():p.error('Use a fresh output path')
    if args.output.suffix.lower() not in ['.png','.npy']:p.error('Output should end in .png or .npy')
    if args.input.suffix.lower()=='.npy':im=np.load(args.input,allow_pickle=False)
    else:im=np.asarray(Image.open(args.input).convert('RGB'),dtype=np.float32)/255.
    if im.shape!=(64,64,3) or not np.isfinite(im).all() or np.max(abs(im))>4:
        p.error('Use finite 64x64x3 RGB on the unit scale. Clipping the observation is unnecessary.')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    cm,weights,dp,dr=paths(args.domain)
    m=args.mode not in ('split','native')
    network,lr=models(args.cm_repo or cm,args.cm_weights or weights,(args.dpir_repo or dp) if m else None,
                      args.dr_weights or dr,device,device=='cuda' and not args.full_precision)
    if args.legacy_operator:
        from functions.svd_operators import SRConv
        t=np.abs((np.arange(16)-7.5)/4)
        k=np.where(t<=1,1.5*t**3-2.5*t**2+1,-.5*t**3+2.5*t**2-4*t+2)
        k=torch.tensor(k/k.sum(),device=device,dtype=torch.float)
        op=SRConv(k/k.sum(),3,256,device,stride=4)
    else:op=Bicubic4(device)
    y=torch.tensor(im,dtype=torch.float32,device=device).permute(2,0,1).contiguous()[None]
    out=restore(y,args.sigma,network,mode=args.mode,drunet=lr,op=op,seed=args.seed)
    data=out[0].permute(1,2,0).contiguous().cpu().numpy()
    assert data.shape==(256,256,3) and np.isfinite(data).all()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('xb') as f:
        if args.output.suffix.lower()=='.npy':np.save(f,data,allow_pickle=False)
        else:Image.fromarray(np.rint(data*255).astype(np.uint8)).save(f,format='PNG')
    print('Restored',args.mode,'on',device,'to',args.output)
if __name__=='__main__':main()
