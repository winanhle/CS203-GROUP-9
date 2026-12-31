"""Independent, stdlib-only audit of the frozen cases and image weighting.
This file never imports a model or any analysis module.
"""
import csv,hashlib,json,math,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1]
r=root/'records'
a=root/'analysis'
load=lambda p:json.loads(p.read_text(encoding='utf8'))
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
avg=statistics.fmean
def tables():
    assert __debug__
    for key in ['dev_lock','confirm_lock','rotation_lock','release_plan','amendment']:
        for name,val in load(r/(key+'.json'))['files'].items():assert val==digest(root/name),name
    plan=load(r/'release_plan.json')
    conf=load(r/'confirm_lock.json')
    assert load(r/'amendment.json')['old_token']==digest(r/'confirm_lock.json')
    assert conf['plan']==digest(r/'release_plan.json') and len(conf['selected'])==32
    assert plan['order']==sorted(range(86,300),key=lambda i:hashlib.sha256(f'paperB-pair-v1-{i}'.encode()).hexdigest())
    assert conf['selected']==plan['order'][:32]
    assert len(set(row['rgb'] for row in conf['review']))==32
    for row in conf['review']:
        assert row['keep'] and row['distance']>6
        f=r/'release'/('face_%s.json'%row['index'])
        assert digest(f)==row['flag'] and load(f)['plan']==conf['plan']
    assert len(list((r/'release').glob('*.json')))==32
    summary={};step=0
    for split in ['dev','confirm','rotation']:
        codes=r/(split+'_lock.json')
        lock=load(codes);audit=load(a/(split+'_audit.json'))
        files={'_'.join(map(str,v))+'.json' for v in lock['cases']}
        assert files==set(audit['hashes'])==set(f.name for f in (r/split).glob('*.json'))
        errors=[];groups={};sums=[];mismatch=[]
        for filename in sorted(files):
            f=r/split/filename
            assert digest(f)==audit['hashes'][filename]
            x=load(f)
            assert x['lock']==digest(codes) and '_'.join(map(str,x['case']))+'.json'==filename
            domain,i,op,s,d,m=x['case']
            seed={'dev':31,'confirm':41,'rotation':51}[split]*1000000+100*i+10*d
            if split!='confirm':seed+=['bed','kod','face'].index(domain)*100000
            assert x['seed']==seed
            if split=='confirm':assert i in conf['selected'] and (not d or i in conf['selected'][:4])
            step+=x['nfe']
            if split=='rotation':
                for test,cells in x['runs'].items():
                    for pair in cells.values():
                        for row in pair:assert abs(row['psnr']+10*math.log10(row['final']))<1e-5
                v=x['runs']
                if m=='cm':
                    def direct(k,metric):
                        return avg(j[metric] for j in v[k]['1_1'])-avg(j[metric] for j in v[k]['0_1'])
                    for metric in ('initial','final'):
                        pred=1.2*(2*direct('base',metric)-direct('low',metric)/.8)
                        value=direct('high',metric)
                        if metric=='initial':assert abs(pred-value)<1e-6
                        summary.setdefault('gain_'+metric+'_error_micro',[]).append((value-pred)*1e6)
                continue
            if 'flip' in x:
                mismatch.append(abs(x['shared']['initial']['C']+x['flip']['initial']['C']))
                assert mismatch[-1]<1e-6
            for key in ('shared','flip','matched'):
                if key not in x:continue
                z=x[key];u=z['initial'];o=z['final']
                for val in (u,o):
                    p,q,t,w=val['mse'];assert abs(val['C']-((p+w)-(q+t))/2)<1e-12
                    assert abs(val['C']-val['odd']-val['even'])<1e-9
                p,q,t,w=o['mse']
                ps=5*math.log10((q*t)/(p*w))
                y=[j['psnr'] for j in z['scores']]
                errors.append(abs((y[0]+y[3]-y[1]-y[2])/2-ps))
                groups.setdefault((op,m,key),{}).setdefault(domain+str(i),[]).append((ps,1e6*o['C'],-5*math.log10(p*w),-5*math.log10(q*t)))
                if split=='confirm' and key=='shared' and m=='cm' and op=='sr':
                    sums.append((domain+str(i),1e6*(o['C']+x['flip']['final']['C'])))
        if split=='rotation':continue
        assert max(errors)<1e-5
        summary[split+'_max_psnr_error']=max(errors)
        expected=load(a/(split+'_summary.json'))
        for (op,m,key),rows in groups.items():
            p0,c0,base,swap=[avg(avg(u[j] for u in v) for v in rows.values()) for j in range(4)]
            tag='_'.join([op,m,key]);v=expected[tag]
            assert len(rows)==v['n'] and abs(p0-v['psnr'][0])<1e-5 and abs(c0-v['C'][0])<1e-8
            summary[split+'_'+tag]=dict(native_or_diagonal=base,crossed=swap,psnr=p0,C=c0)
        if sums:
            v=[avg(u for j,u in sums if i==j) for i in sorted({j for j,u in sums})]
            summary['max_input_exchange_error']=max(mismatch)
            summary['sum_of_output_contrasts_micro']=[min(v),avg(v),max(v)]
            summary['abs_sum_mean_micro']=avg(map(abs,v))
    assert step==3504
    print('Checks passed. 3504 retained calls. 32 released images. No model loaded.')
    print('Primary readout',summary['confirm_sr_cm_shared'])
    print('Gain errors',summary['gain_final_error_micro'])
    return summary
if __name__=='__main__':
    result=tables()
    ref=a/'independent_check.json'
    if not ref.exists():ref.write_text(json.dumps(result,indent=1),encoding='utf8')
    else:
        original=load(ref)
        assert abs(result['confirm_sr_cm_shared']['psnr']-original['confirm_sr_cm_shared']['psnr'])<1e-10
    if (root/'SHA256SUMS').exists():
        for line in (root/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert digest(root/f)==h,f
        print('Manifest verified.')
