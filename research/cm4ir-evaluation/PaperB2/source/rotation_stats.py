from readout import *
def main():
    paths=R/'rotation';t=R/'rotation_lock.json';l=read(t)
    for k,h in l['files'].items():assert sha(P/k)==h
    results=[];n=0;time=0.;checks={}
    for a in l['cases']:
        f=paths/('_'.join(map(str,a))+'.json')
        obj=read(f);checks[f.name]=sha(f)
        assert obj['case']==a and obj['lock']==sha(t)
        n+=obj['nfe'];time+=obj['seconds']
        for test,c in obj['runs'].items():
            row=dict(image=a[0]+str(a[1]),solver=a[-1],test=test)
            for k in ['initial','final','psnr','lpips','ssim','clean_rmse']:
                def mean(keys):return float(np.mean([r[k] for name in keys for r in c[name]]))*(1e6 if k in ['initial','final'] else 1)
                z=mean(['1_1'])
                row[k]=z-mean(['0_1'])
                if test=='base':
                    x=mean(['0_1','0_-1']);y=mean(['0.5_1','0.5_-1'])
                    for q,v in zip(['at0','mid','at1','gap','dev'],[x,y,z,z-x,y-(x+z)/2]):row[k+'_'+q]=v
            results.append(row)
    g=pd.DataFrame(results)
    assert n==312 and len(g)==42 and g.initial_dev.abs().max()<1
    g.to_csv(O/'rotation_images.csv',index=False)
    avg=g.groupby(['solver','test']).mean(numeric_only=True)
    avg.to_csv(O/'rotation_means.csv')
    out={}
    for m in ['cm','pnp']:
        v=avg.loc[(m,'base')]
        rows=g[(g.solver==m)&(g.test=='base')]
        print(m,v.final_gap,v.final_dev)
        out[m]=dict(ratio=abs(v.final_dev/v.final_gap) if v.final_gap else None,failed=int((rows.final_dev.abs()>.1*rows.final_gap.abs()).sum()),
                    max_input_error=float(rows.initial_dev.abs().max()))
    out['mute']=abs(avg.loc[('cm','mute'),'final']/avg.loc[('cm','base'),'final'])
    save(O/'rotation_audit.json',dict(hashes=checks,nfe=n,seconds=time,stats=out))
    print(avg[['initial','final','psnr']]);print(out)
if __name__=='__main__':main()
