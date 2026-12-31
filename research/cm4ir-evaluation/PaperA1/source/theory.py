"""Operator-only calculations, independent of all benchmark images and networks."""
import json
from pathlib import Path
import numpy as np

def spectrum():
    w=np.abs(np.arange(16)-7.5)/4
    h=np.where(w<=1,1.5*w**3-2.5*w*w+1,-.5*w**3+2.5*w*w-4*w+2)
    h=h/h.sum()
    m=np.zeros((64,256))
    for r in range(64):
        for j,t in enumerate(h):
            k=4*r+j-6
            k=-k-1 if k<0 else (511-k if k>=256 else k)
            m[r,k]+=t
    s=np.linalg.svd(m,compute_uv=False)
    return np.outer(s,s).flatten()

def cap_table():
    s=spectrum()
    assert abs(min(s)-.121464)<.0001 and abs(max(s)-.25)<.0001
    out={}
    for sigma,idx,gamma in [(.025,400,.7),(.050,250,.2)]:
        q=2*sigma/s
        a=np.prod(1-np.linspace(.0001,.02,1000)[:idx+2])
        values=[]
        for t in range(4):
            noise=np.sqrt(1-a)
            g=np.minimum(1,noise/q)
            scalar=min(1,noise/q.mean())
            assert max(q*g)<=noise+1e-10
            values.append(dict(call=t+1,tau=noise,active=np.mean(g<1),
               min_gain=min(g),max_gain=max(g),history_bound=max(1-g),
               direct_variance_ratio=np.mean((g*q)**2)/np.mean(q*q),
               scalar_gain=float(scalar),scalar_relative_max_noise=max(q*scalar)/noise))
            a=min(.9999,(1+gamma)*a)
        out[str(sigma)]=dict(q_min=min(q),q_max=max(q),rows=values)
    return out

def tests():
    rng=np.random.default_rng(71919)
    for _ in range(100):
        n=8
        q=rng.uniform(.1,1,n)
        t=rng.uniform(.2,.8)
        s=np.diag(q)
        g=np.diag(np.minimum(1,t/q))
        other=rng.normal(size=(n,n))
        other=other*(t/np.linalg.norm(other@s,2))
        eye=np.eye(n)
        assert np.linalg.norm(g@s,2)<=t+1e-12
        assert np.linalg.norm(eye-g,'fro')<=np.linalg.norm(eye-other,'fro')+1e-12
        x,v,z,w=rng.normal(size=(4,n))
        b=lambda u:(eye-g)@u+g@z
        assert np.linalg.norm(b(v)-b(x))<=np.linalg.norm(eye-g,2)*np.linalg.norm(x-v)+1e-12
        change=lambda l:np.mean(((v+l*w)-x)**2)-np.mean((v-x)**2)
        assert abs(change(.65)-np.mean(1.3*(v-x)*w+.65**2*w**2))<1e-11

if __name__=='__main__':
    tests()
    scores=cap_table()
    path=Path(__file__).resolve().parents[1]/'analysis'/'spectral.json'
    path.write_text(json.dumps(scores,indent=1),encoding='utf-8')
    for k,d in scores.items():
        print(k, 'nominal continuous-arithmetic schedule')
        for row in d['rows']:
            print(' '.join(f'{n}={v:.4f}' for n,v in row.items()))

