"""Fit and inspect only the old 64-image LSUN calibration panel."""
from pathlib import Path
import json,numpy as np
from features import vec,apply_coef
ROOT=Path(__file__).resolve().parents[1]
def inputs(z):
    return vec(z['moments'],z['energy'],z['domain'],z['sigma']/1000.)
def group(z):return z['domain']+str(z['sigma'])
def train(rows):
    x=np.array([inputs(r) for r in rows])
    y=np.array([r['slope'] for r in rows])
    w=np.array([r['energy']/r['mse'] for r in rows])
    w/=w.sum()
    u=np.mean(x,0);s=np.std(x,0)
    x=(x-u)/s
    m=w@x;v=w@y
    # Weighted relative preclip squared loss, fixed ridge 0.1. Unpenalized intercept.
    h=x-m
    a=np.linalg.solve((h.T*w)@h+.1*np.eye(len(s)),(h.T*w)@(y-v))
    fixed={}
    for k in sorted(set(map(group,rows))):
        b=np.array([group(r)==k for r in rows])
        fixed[k]=float(np.clip(np.average(y[b],weights=w[b]),-.25,.50))
    return dict(mean=u.tolist(),scale=s.tolist(),intercept=float(v-a@m),w=a.tolist(),cell=fixed)
def main():
    rows=json.loads((ROOT/'calibration.json').read_text(encoding='utf8'))
    assert len(rows)==256
    params={}
    for k in ('loop','delta'):
        data=[r for r in rows if r['branch']==k]
        params[k]=train(data)
        print(k,params[k]['cell'])
        err=[]
        for r in data:
            fit=train([q for q in data if (r['domain'],r['index'])!=(q['domain'],q['index'])])
            pred=apply_coef(fit,inputs(r))
            err.append([(a*r['cross']+a*a*r['energy'])/r['mse'] for a in [.15,fit['cell'][group(r)],pred]])
        print('LOO relative MSE sensitivity to fixed, cell, fitted',np.mean(err,0))
    (ROOT/'coefficients.json').write_bytes(json.dumps(params,indent=2).encode())
if __name__=='__main__':main()
