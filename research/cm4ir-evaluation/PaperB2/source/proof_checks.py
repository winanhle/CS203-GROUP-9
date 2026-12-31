"""CPU regression checks for algebra in Paper B. Synthetic vectors only, no empirical results."""
import itertools
import numpy as np

rng = np.random.default_rng(713031)
dot = lambda x,y: (x @ y)/x.size
sq = lambda x: dot(x,x)
check = lambda x,y: np.testing.assert_allclose(x,y,rtol=2e-11,atol=2e-11)
signs = (1,-1)
cells = list(itertools.product(signs,repeat=2))
def components(z):
    return [sum(z[s,t]*s**a*t**b for s,t in cells)/4 for a,b in [(0,0),(1,0),(0,1),(1,1)]]
def difference(z,x):
    return sum(s*t*sq(z[s,t]-x) for s,t in cells)/2

def trial():
    A = rng.normal(size=(3,8))
    B = np.linalg.pinv(A)
    P = B @ A
    I = np.eye(A.shape[1])
    x,m,d,v = rng.normal(size=(4,8))
    e = rng.normal(size=(2,3))
    k = rng.uniform(.1,1.)
    delta = (e[0]-e[1])/2
    q,r,b = (I-P)@d, k*P@(d-v), B@delta
    h = q+r
    def corners(h,b):
        return {(s,t):m+s*h+t*b for s,t in cells}
    z = corners(h,b)
    swap = corners(q-r,b)
    check(difference(z,x),4*dot(h,b))
    check(difference(z,x),-difference(swap,x))
    check(sq(h),sq(q-r))
    g = rng.uniform(.1,1.4)
    Br = A.T @ np.linalg.inv(A@A.T + .02*np.eye(A.shape[0]))
    a = (I-g*Br@A)@d
    c = g*Br@delta
    f = k*(d-v)
    check(difference(corners(a+f,c),x)+difference(corners(a+f-2*P@f,c),x),8*dot(a,c))
    W = rng.normal(size=(8,8))
    dec = lambda t: np.tanh(W@t+.1)
    Z = {p:dec(y) for p,y in z.items()}
    S = {p:dec(y) for p,y in swap.items()}
    center,H,D,w = components(Z)
    odd = 4*dot(H,D)
    check(difference(Z,x),odd+4*dot(center-x,w))
    check(odd,(sq(Z[1,1]-Z[-1,-1])-sq(Z[1,-1]-Z[-1,1]))/4)
    for coeff in signs:
        cross = sum((s if coeff==1 else t)*u*sq(dec(m+s*q+t*r+u*b)-x)
                    for s,t,u in itertools.product(signs,repeat=3))/2
        check(difference(Z,x)+coeff*difference(S,x),cross)
        R = .17
        check(difference(Z,center+coeff*R*w/np.sqrt(sq(w))),odd-4*coeff*R*np.sqrt(sq(w)))
    v=P@v
    slope=dot(d,v)/sq(v)
    check(dot((I-g*P)@d+k*(d-v),v)/sq(v),(1-g+k)*slope-k)
    M=.13*np.linalg.inv(A.T@A+.13*I)
    check(dot(M@d+(I-M)@(v-d),v),dot(v,(2*M-I)@d)+dot(v,(I-M)@v))
    histories=[dec(B@y) for y in e]
    def risk(rho):
        return sum(sq(histories[i]+B@(rho*e[i]+s*np.sqrt(1-rho**2)*e[1-i])-x)
                   for i in range(2) for s in signs)/4
    rho=rng.uniform()
    check(risk(rho),(1-rho)*risk(0)+rho*risk(1))

if __name__=='__main__':
    for index in range(100):
        trial()
    print('100 deterministic algebra checks passed. No study records or networks accessed.')
