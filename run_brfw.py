# ý tưởng của Nguyễn Trần Hiệu , chưa tích hợp vào main.py để chạy

import numpy as np, sys
from brfw import *
def ex41():
    M=np.array([[1e-3,-40],[40,1e-3]]); return dict(name="4.1",G=lambda u:M@u,U=Box(-1,1,2),u0=[.95,.8],us=np.zeros(2),L=np.linalg.norm(M,2),tol=1e-9,mi=400)
def ex42(n=500):
    i=np.arange(n); a=0.18+0.08*i/(n-1)
    M=np.diag(4+0.5*i/(n-1))+np.diag(np.full(n-1,.18),1)+np.diag(np.full(n-1,.18),-1)
    us=0.35*a; q=-M@us; return dict(name=f"4.2 n={n}",G=lambda u:M@u+q,U=Box(0,a,n),u0=.85*a,us=us,L=np.linalg.norm(M,2),tol=1e-6,mi=100000)
def ex43(n=1000,seed=0):
    rng=np.random.default_rng(seed); N=rng.standard_normal((n,n)); R=rng.standard_normal((n,n))
    M=N@N.T+0.5*(R-R.T)+np.diag(rng.uniform(1,3,n)); M*=10/np.linalg.norm(M,2)
    us=np.full(n,.5); q=-M@us; return dict(name=f"4.3 n={n}",G=lambda u:M@u+q,U=Box(0,1,n),u0=np.ones(n),us=us,L=10.0,tol=1e-5,mi=500000)
def ex44(n=1000,seed=0):
    rng=np.random.default_rng(seed); K=rng.normal(0,np.sqrt(1/n),(n,n)); S=.5*(K-K.T); S*=5/np.linalg.norm(S,2); A=S+.1*np.eye(n)
    return dict(name=f"4.4 n={n}",G=lambda u:A@u/(1+u@u),U=Box(-.5,.5,n),u0=np.full(n,.5),us=np.zeros(n),L=np.linalg.norm(A,2),tol=1e-6,mi=500000)
def ex45(n=100):
    M=np.diag(np.linspace(3,1,n))+np.diag(np.full(n-1,-8.),1)+np.diag(np.full(n-1,8.),-1)
    us=np.full(n,.45); q=-M@us; u0=np.zeros(n); u0[0],u0[1]=.95*n,.02*n
    return dict(name=f"4.5 n={n}",G=lambda u:M@u+q,U=ScaledSimplex(n),u0=u0,us=us,L=np.linalg.norm(M,2),tol=1e-5,mi=1000000)
if __name__=="__main__":
    which=sys.argv[1:] or ["41","42","43","44","45"]
    P={"41":ex41,"42":ex42,"43":ex43,"44":ex44,"45":ex45}
    for w in which:
        p=P[w](); u,k,t,e=br_fw(p['G'],p['U'],p['u0'],p['L'],p['us'],p['tol'],p['mi'])
        print(f"{p['name']:12s} iters={k:7d} time={t:9.4f}s err={e:.3e}",flush=True)
