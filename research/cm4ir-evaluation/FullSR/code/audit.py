"""Offline evidence checks. No model inference or external project imports."""
from pathlib import Path
import csv,hashlib,json,numpy as np
from analyze import R,P,read,sha
T=R/'tables'
def check():
    d=read(R/'design.json')
    earlier=R.parent/'PaperB2/analysis'
    take=read(R/'calibration.json')
    for row in take:
        i=row['index'];t=row['domain'];s=row['sigma']
        f=P/f'amplitude/test/{t}_{i}_{s}_0.json'
        assert sha(f)==row['source']
        z=read(f)['diagnostics'][row['branch']]
        for out,key in [('cross','cross'),('energy','energy'),('mse','before')]:
            assert row[out]==z[key]
    hist=read(P/'followup/effects.json')
    matched=[read(P/r['record']) for r in d['records'] if r['status']=='matched']
    assert len(matched)==128
    for k in ['common','plain3','feedback','flipped']:
        v=hist['0_macro_loop-vs-'+k]
        for m in ('psnr','ssim','lpips'):
            y=np.mean([z['runs']['loop'][m]-z['runs'][k][m] for z in matched])
            assert abs(y-v['diff'][m][0])<1e-9,(k,m,y)
    old=read(earlier/'confirm_summary.json')
    with (earlier/'confirm_images.csv').open(encoding='utf-8-sig') as f:allrows=list(csv.DictReader(f))
    faceids=set()
    for g,v in [('cm','shared'),('pnp','shared'),('dp','shared'),('cm','flip')]:
        rows=[x for x in allrows if x['op']=='sr' and x['test']==v and x['solver']==g]
        assert len(rows)==32,(g,len(rows))
        faceids.update(int(x['image'].removeprefix('face')) for x in rows)
        for m in ['inputC','C','psnr','lpips','odd','even']:
            assert abs(np.mean([float(z[m]) for z in rows])-old[f'sr_{g}_{v}'][m][0])<1e-8
    assert len(faceids)==32 and faceids.isdisjoint(read(R/'transfer/plan.json')['idx'])
    clip=list(csv.DictReader((P/'followup/correction.csv').open(encoding='utf8')))
    assert len(clip)==128 and all(int(z['certified'])==int(z['corrected'])==1 for z in clip)
    mat=read(T/'effects.json');flow=read(T/'other.json')
    core=mat['new']['macro_pooled'];q=core['effects']['loop-delta'];b=core['effects']['loop_adapt-loop_cell']
    assert q['ci']['psnr'][0]>0 and q['ci']['lpips'][1]<0 and q['ci']['psnr'][1]<.1
    assert b['ci']['psnr'][0]>0 and b['ci']['lpips'][1]<.001
    assert core['n']==434 and mat['full']['macro_pooled']['n']==600
    assert q['win']==[306,381,287,34] and flow['fit-CM_macro_pool']['win']==[347,408,333]
    assert read(T/'crossover.json')['0_diff']['negative'][4]==32
    for k in ('loop','delta'):
        for v in ('psnr','ssim','lpips','null','row'):
            for name in ('cat_25','bed_25','cat_50','bed_50'):
                a=mat['new'][name]['means'][k][v];assert np.isfinite(a)
    assert len(read(T/'integrity.json')['files'])==1200
    assert len(list(csv.DictReader((T/'scores.csv').open(encoding='utf8'))))==11200
    # Verify the cached images and the documented illustration selection.
    for t in ['cat','bed']:
        for s in [25,50]:
            subset=[]
            for e in d['records']:
                if e['group']!=t or e['sigma']!=s or e['status']!='additional':continue
                z=read(R/e['record'])
                if z['example']:subset.append((z['runs']['loop']['psnr']-z['runs']['delta']['psnr'],e['index']))
            assert len(subset)==17
            idx=sorted(subset)[8 if s==25 else 0][1]
            assert idx=={('cat',25):268,('cat',50):118,('bed',25):61,('bed',50):278}[t,s]
    print('OK. Prior cohorts, calibration provenance, joint gates, case counts, and figure selection.')
if __name__=='__main__':check()

