from replay import *
from solver import split_restore
from prior_core import cm as cmcode

def solve(c,**kw):
    p=params(c,'cm',1.)
    return split_restore(c.y,c.op,c.sd*2,p.ts,c.noise,lambda u,t,j:decode(c,u,t,0.),**kw)

def tuned(c,gains,keep=1.):
    p=params(c,'cm',1.)
    op=c.op
    for j,t in enumerate(p.ts):
        if j==0:u=op.A_pinv_add_eta(c.y,eta=0.).view_as(c.noise[0])+t*c.noise[0]
        else:
            bp=op.A_pinv_add_eta(op.A(x)-c.y,eta=0.).view_as(x)
            carry=t*(.99**.5)*((x-u)/p.ts[j-1])
            if j==3 and keep!=1:
                carry=carry+(keep-1)*project(op,'sr',carry)
            u=x-gains[j-1]*bp+(t*.1)*c.noise[j]+carry
        x=decode(c,u,t,0.)
    return x

grid={'t080':partial(tuned,gains=(.8,)*3),'t120':partial(tuned,gains=(1.2,)*3),
      'tlate':partial(tuned,gains=(1.,1.,1.2)),'tfront':partial(tuned,gains=(1.15,1.,1.25)),
      'tlastlo':partial(tuned,gains=(1.,1.,.8)),'prev':partial(tuned,gains=(1.,)*3,keep=0.),
      'half':partial(tuned,gains=(1.,)*3,keep=.5),
      'split':solve,'fix':partial(solve,rule='fixed'),'scalar':partial(solve,rule='scalar'),
      'adaptive':partial(solve,rule='budget'),'square':partial(solve,rule='power'),
      'conservative':partial(solve,gain=.90),'boost':partial(solve,gain=1.1),
      'mean':partial(solve,history=-.5),'accel':partial(solve,history=.5),
      'temp':partial(solve,carry=(1.,1.,1.06)),
      'temper':partial(solve,carry=(1.,1.,.94))}

def freeze_grid(file,name,tasks,methods,extra=()):
    k=R/(name+'_lock.json')
    deps=[SRC/x for x in ('core.py','preflight.py','replay.py','solver.py','trial.py')]
    files=sorted(set(deps+[Path(file)]+list(extra)))
    freeze(k,dict(utc=read(k)['utc'] if k.exists() else utc(),source={str(f.relative_to(ROOT).as_posix()):sha(f) for f in files},
                  tasks=tasks,methods=list(methods)))
    return sha(k)
def cases():
    return [tuple(a) for a in read(R/'pilot_lock.json')['tasks']]
@torch.inference_mode()
def main():
    tasks=cases()
    token=freeze_grid(__file__,'trial',tasks,grid)
    net=setup()
    run_grid(net,'trial',grid,tasks,token)
if __name__=='__main__':main()
