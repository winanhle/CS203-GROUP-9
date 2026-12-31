"""Summarise every attempted variant. The experimental choices are exploratory."""
from pathlib import Path
import json,hashlib,statistics,csv
root=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text('utf8'))
def main():
    stats={}
    rows=[]
    hashes={}
    for group in ['pilot','trial','cheap','bridge']:
        path=root/'records'/(group+'_lock.json')
        lock=load(path)
        assert len(lock['tasks'])==12
        for tag,i,s,d in lock['tasks']:
            key=f'{tag}_{i}_{s}_{d}.json'
            p=root/'records'/group/key
            hashes[p.relative_to(root).as_posix()]=sha(p)
            ref=load(root/'records/pilot'/key)
            z=load(p)
            assert z['lock']==sha(path) and z['seed']==ref['seed'] and z['sha']==ref['sha']
            for name,m in z['runs'].items():
                v={k:m[k] for k in ['psnr','lpips','ssim','clean']}
                rows.append(dict(stage=group,domain=tag,index=i,sigma=s,method=name,**v))
                stats.setdefault(f'{s}_{name}',[]).append({k:x-ref['runs']['base'][k] for k,x in v.items()})
    result={}
    for name,r in stats.items():
        assert len(r)==6
        result[name]={k:statistics.mean(v[k] for v in r) for k in r[0]}
        result[name]['wins']=sum(v['psnr']>0 for v in r)
    out=root/'analysis'
    with (out/'development.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'selection.json').write_text(json.dumps(dict(scores=result,hashes=hashes),indent=1),encoding='utf-8')
    for s in [25,50]:
        for name in ['split','prev','scalar','loop_65','pre_65','anchor_65','first_65','full_65','loop_35','loop_100']:
            r=result[f'{s}_{name}']
            print(s,name,*(round(j,4) for j in r.values()))
if __name__=='__main__':main()
