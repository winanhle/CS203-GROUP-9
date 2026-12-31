"""Check the portable interface on two saved display cases. No study data are overwritten."""
from infer import network,estimate,ROOT,torch,np,json
@torch.inference_mode()
def verify():
    results={}
    for t,i,s in [('cat',268,25),('bed',278,50)]:
        key=f'{t}_{i}_{s}'
        d=json.loads((ROOT/f'trials/{key}.json').read_text(encoding='utf8'))
        cm,dr,op=network(t,'cuda',True)
        with np.load(ROOT/f'examples/{key}.npz') as f:
            x=torch.tensor(f['truth'],device='cuda').permute(2,0,1).contiguous().float()[None]/255*2-1
            goal=f['loop_adapt']
        b=op.A(x)
        y=b+2*(s/1000)*torch.randn(b.shape,generator=torch.Generator(device='cuda').manual_seed(d['seed']),device='cuda')
        pred,a=estimate(((y+1)/2).view(1,3,64,64),s/1000,t,cm,dr,d['seed'],op)
        ps=float(-10*(pred-(x+1)/2).square().mean().log10())
        img=(pred[0].permute(1,2,0)*255).round().cpu().numpy()
        diff=dict(gain_change=a-d['diagnostics']['loop']['adaptive'],psnr_change=ps-d['runs']['loop_adapt']['psnr'],
            mean_abs_8bit=float(np.abs(img-goal).mean()),max_abs_8bit=float(np.max(abs(img-goal))))
        print(key,diff,flush=True)
        results[key]=diff
        del cm,dr,op
    (ROOT/'tables/interface.json').write_text(json.dumps(results,indent=2),encoding='utf8')
if __name__=='__main__':verify()

