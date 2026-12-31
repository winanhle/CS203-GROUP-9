"""Materialize only the previously scored calibration observations. No CM or DR inference."""
from pathlib import Path
import sys,csv,json,hashlib
HOME=Path(__file__).resolve().parents[1]
P=HOME.parent/'PaperA1'
sys.path.insert(0,str(P/'source'))
from panel import data_maps,make_case,read,NS,torch,sha
from prior_core import ops
from features import evidence,vec

def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tab=data_maps()
    obj=NS(ops=ops())
    R=P/'amplitude'
    trial=read(R/'panel.json')
    hashes=read(R/'integrity.json')['test_hashes']
    rows=[]
    by={(r['group'],r['index']):r for r in trial['review'] if r['keep']}
    for t,i,s,d in trial['tasks']:
        f=R/'test'/f'{t}_{i}_{s}_{d}.json'
        assert sha(f)==hashes[f.name]
        r=read(f)
        obj.domain=t
        c,ref=make_case(obj,tab,by[t,i],s,d)
        assert ref.seed==r['seed'] and sha(ref.path)==r['sha']
        mom=evidence((c.y.reshape(1,3,64,64)+1)/2,c.sd).tolist()
        for k in ['loop','delta']:
            z=r['diagnostics'][k]
            rows.append(dict(domain=t,index=i,sigma=s,branch=k,energy=z['energy'],cross=z['cross'],
                       mse=z['before'],slope=-z['cross']/(2*z['energy']),moments=mom,source=hashes[f.name]))
    dest=HOME/'calibration.json'
    dest.write_text(json.dumps(rows,indent=1,allow_nan=False),encoding='utf8')
    print(len(rows),'calibration records from previous amplitude data',flush=True)
if __name__=='__main__':main()
