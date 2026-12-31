"""A low-resolution correction, costed separately from any four-call candidate."""
from trial import *
def aux_net():
    net=old.UNetRes(in_nc=4,out_nc=3,nc=[64,128,256,512],nb=4,act_mode='R',downsample_mode='strideconv',upsample_mode='convtranspose')
    weight=old.dp/'model_zoo/drunet_color.pth'
    net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    return net.eval().cuda()
def lr_target(c):
    low=(c.y.reshape(-1,3,64,64)+1.)/2
    return (2*c.net.dr(torch.cat([low,torch.full_like(low[:,:1],c.sd)],1))-1.).flatten(1)
def rectify(c,x,z,fraction=.5,detail=0.):
    dx=c.op.A_pinv_add_eta(z-c.op.A(x),eta=0.).reshape_as(x)
    if detail:
        dx=dx+detail*(x-project(c.op,c.k,x))
    return (x+fraction*dx).clamp(-1,1)
def diagnose(ref,x,z):
    A=ref.op
    dx=A.A_pinv_add_eta(z-A.A(x),eta=0.).reshape_as(x)
    r=(x-ref.hr).double()/2
    u=dx.double()/2
    e=project(A,ref.k,r.float()).double()
    return dict(mse=float(r.square().mean()),row=float(e.square().mean()),null=float((r-e).square().mean()),
                cross=float((2*r*u).mean()),change=float(u.square().mean()),correction_leak=float((dx-project(A,ref.k,dx)).square().mean().sqrt()/2))

