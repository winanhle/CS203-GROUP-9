from correct import *
import lpips
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.hub.set_dir(str(B/'work/torch-hub'))
    from prior_core import ops
    net=NS(ops=ops(),dr=aux_net(),judge=lpips.LPIPS(net='vgg',verbose=False).cuda().eval())
    tasks=cases()
    srcs=['base','clean','quiet']
    strengths=[.35,.65,1.]
    dest=R/'cheap';dest.mkdir(exist_ok=True)
    token=freeze_grid(__file__,'cheap',tasks,[srcs,strengths],[SRC/'correct.py',R/'pilot_lock.json'])
    for t,i,s,d in tasks:
        key=tagkey(t,i,s,d)
        path=dest/(key+'.json')
        if path.exists():
            assert read(path)['lock']==token
            continue
        net.domain='face' if t=='face' else 'bed'
        pilot=read(R/'pilot'/(key+'.json'))
        c,ref=newcase(net,t,i,s,pilot['seed'])
        assert sha(ref.path)==pilot['sha']
        now=clock(); z=lr_target(c);duration=clock()-now
        item=dict(lock=token,group=t,index=i,sigma=s,draw=d,seed=ref.seed,sha=pilot['sha'],runs={},diagnostic={},lr_seconds=duration)
        for method in srcs:
            x=load_result(t,i,s,d,method)
            assert abs(psnr(x,ref)-pilot['runs'][method]['psnr'])<1.e-5
            item['diagnostic'][method]=diagnose(ref,x,z)
            for l in strengths:
                name=method+'_r'+str(round(l*100))
                result=rectify(c,x,z,l)
                item['runs'][name]=score(ref,result)
        save(path,item)
        print(key,[(k,round(v['psnr'],3),round(v['lpips'],4)) for k,v in item['runs'].items()],flush=True)
if __name__=='__main__':main()
