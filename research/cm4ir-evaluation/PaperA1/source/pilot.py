from replay import *
grid={'base':plain, 'delta':partial(plain,deltas=True),'init':partial(spectral,mode='init'),
    'balance':spectral,'fresh':partial(spectral,mode='fresh'),'soft':partial(spectral,mode='soft'),
    'clean':partial(spectral,mode='clean'),'quiet':partial(spectral,noise=.35),
    'less':partial(spectral,gain=.82),'more':partial(spectral,gain=1.22),
    'nlow':partial(spectral,null=.8),'nhi':partial(spectral,null=1.12)}
tasks=[(t,i,s,0) for t,ids in [('face',[11,19,32]),('bed',[14,49]),('kod',[4])] for i in ids for s in [50,25]]
@torch.inference_mode()
def main():
    env=read(ROOT/'reuse/environment.json')
    assert env['assets']==assets() and env['torch']==str(torch.__version__)
    token=lock_grid(__file__,'pilot',tasks,grid)
    net=setup()
    check=check_ops(net)
    save(R/'precheck.json',dict(operators=check,hardware=torch.cuda.get_device_name(),torch=str(torch.__version__),numpy=np.__version__))
    for s in [50,25]:
        p=params(NS(net=net,s=s,k='sr',sd=s*.001),'cm',1)
        print('schedule',s,[v.item() for v in p.ts],flush=True)
    run_grid(net,'pilot',grid,tasks,token,True)
if __name__=='__main__':main()
