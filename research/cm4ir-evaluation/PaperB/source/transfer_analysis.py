"""Analyze every direct retention curve and report all strict reversals."""
from analyze import *
def main():
    T=R/'transfer'
    lock=read(T/'followup_lock.json')
    for path,h in lock['hashes'].items():assert sha(root/path)==h,path
    rows=[]; hashes={};sec=0
    for case in lock['cases']:
        t,i,k,s,d,m=case
        p=T/('_'.join(map(str,case))+'.json');z=read(p)
        assert z['case']==case and z['nfe']==8 and z['anchor_gap']<.001 and z['token']==sha(T/'followup_lock.json')
        sec+=z['wall_seconds']
        hashes[p.name]=sha(p)
        curve=z['curve'];assert [w['r'] for w in curve]==lock['grid']
        inp=min(curve,key=lambda w:w['input_mse'])
        out=min(curve,key=lambda w:w['mse'])
        g=inp['r']-out['r'];loss=out['psnr']-inp['psnr']
        rows.append(dict(identity=t+str(i),operator=k,noise=s,draw=d,r_in=inp['r'],r_out=out['r'],gap=g,
            regret=loss,native_regret=out['psnr']-curve[-1]['psnr'],violation=int(g<0),material=int(g<0 and loss>=.01),
            input_change=curve[0]['input_mse']-curve[-1]['input_mse'],output_change=curve[0]['mse']-curve[-1]['mse'],
            measured_change=curve[0]['output_row']-curve[-1]['output_row'],anchor_gap=z['anchor_gap']))
    a=pd.DataFrame(rows)
    assert len(a)==42
    a.to_csv(root/'analysis/retention_transfer.csv',index=False)
    rng=np.random.default_rng(29122026)
    ix=rng.integers(0,3,(20000,9))+np.repeat([0,3,6],3)[None,:]
    result=dict(followup=sha(T/'followup_lock.json'),nfe=336,seconds=sec,hashes=hashes,max_anchor_error=float(a.anchor_gap.max()))
    for k,x in a.groupby('operator'):
        assert len(x)==21
        w=x.groupby(['identity','noise']).mean(numeric_only=True).groupby('identity').mean()
        assert len(w)==9
        one=dict(positive=int((x.gap>0).sum()),ties=int((x.gap==0).sum()),violations=int(x.violation.sum()),material_count=int(x.material.sum()))
        for field in ['gap','regret','native_regret','violation','material']:
            v=w[field].to_numpy()
            one[field]=[float(v.mean()),*np.quantile(v[ix].mean(1),[.025,.975]).tolist()]
        one['tendency']=one['gap'][0]>=.10 and one['gap'][1]>0
        result[k]=one
        print(k,one)
    print(a.loc[a.violation>0,['identity','operator','noise','draw','r_in','r_out','regret']].to_string(index=False))
    write(root/'analysis/retention_summary.json',result)
if __name__=='__main__':main()
