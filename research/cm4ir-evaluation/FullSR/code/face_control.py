"""Post hoc check. PnP-CM at its released CelebA-HQ operating point.
Load ONLY previously released 32 A1 face positions, first draw, sigma 0.05.
The 150 unused positions are not selected or decoded. No transfer claims on LSUN.
"""
from full import P,HOME,sha,read,make_net,make_case,check_assets,set_prior,data_maps,score,timed,NS,torch,freeze,utc
from core import config,official
import os,json
D=HOME/'transfer'
@torch.inference_mode()
def main():
    assert check_assets()==read(HOME/'design.json')['assets']
    p=P/'records/panel.json';token=sha(p)
    assert token=='c1bded1763b65ec1bb6e26c154601a8821cd74191a17d63e5f9d91accdbe17ef'
    ids=read(p)['accepted']['face']
    assert len(set(ids))==len(ids)==32
    hashes=read(P/'analysis/integrity.json')['test_hashes']
    cfg=config('sr')
    check=dict(iN=150,gamma=.2,rhos=[-4.,4.],deltas=[.3,.05,.2,.2],mu_0=.2)
    assert cfg==check
    lock=D/'plan.json'
    freeze(lock,dict(panel=token,idx=ids,utc=read(lock)['utc'] if lock.exists() else utc(),sigma=50,
           code=sha(HOME/'code/face_control.py'),cfg=cfg,analysis='exploratory paired first draw prior face panel'))
    tables=data_maps();net=make_net();set_prior(net,'face')
    for i in ids:
        dest=D/f'face_{i}.json'
        if dest.is_file():
            assert read(dest)['plan']==sha(lock)
            continue
        past=P/f'records/test/face_{i}_50_0.json'
        assert sha(past)==hashes[past.name]
        e=read(past);assert e['index']==i and e['lock']==token
        c,ref=make_case(net,tables,dict(group='face',index=i,sha=e['sha'],keep=True),50,0)
        assert ref.seed==e['seed']
        init=torch.zeros_like(c.noise[0])
        ctx=NS(**vars(c),a=c.op.At(c.y).view_as(init),init=init)
        result,dt=timed(c,lambda:official(ctx,cfg,4),4,0)
        scores=score(ref,result)
        tmp=dest.with_suffix('.tmp')
        tmp.write_bytes(json.dumps(dict(plan=sha(lock),index=i,seed=ref.seed,sha=e['sha'],source=sha(past),pnp=scores,seconds=dt),indent=1,allow_nan=False).encode())
        os.replace(tmp,dest)
        print(i,'saved',flush=True)
    print('FACE CONTROL COMPLETE',flush=True)
if __name__=='__main__':main()

