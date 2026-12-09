# idea của Nguyễn Trần Hiệu , chưa tích hợp vào main.py để chạy

"""Ball-Restricted Frank-Wolfe (BR-FW) cho VIP.
LMO trên U_k = U ∩ B(u_k, r_k), tâm = iterate hiện tại (đảm bảo u_k ∈ U_k, d_k=0 <=> u_k nghiệm).
Phần còn lại (probing theta_hat, projection-correction) giữ nguyên như Algorithm 1 của bài báo."""
import numpy as np, time

class Box:
    def __init__(s, lo, hi, n): s.lo=np.broadcast_to(np.asarray(lo,float),(n,)).copy(); s.hi=np.broadcast_to(np.asarray(hi,float),(n,)).copy()
    def proj(s,x): return np.clip(x,s.lo,s.hi)
    def lmo(s,g): return np.where(g>0,s.lo,s.hi)
    def theta_bar(s,u,p):
        with np.errstate(divide='ignore',invalid='ignore'):
            t=np.where(p>0,(s.hi-u)/p,np.where(p<0,(s.lo-u)/p,np.inf))
        return t.min()

class ScaledSimplex:  # {u>=0, sum u <= n}
    def __init__(s,n): s.n=n; s.c=float(n)
    def proj(s,x):
        y=np.maximum(x,0.0)
        if y.sum()<=s.c: return y
        v=np.sort(x)[::-1]; css=np.cumsum(v)-s.c
        k=np.arange(1,len(x)+1); rho=np.nonzero(v-css/k>0)[0][-1]
        return np.maximum(x-css[rho]/(rho+1),0.0)
    def lmo(s,g):
        z=np.zeros(s.n); i=np.argmin(g)
        if g[i]<0: z[i]=s.c
        return z
    def theta_bar(s,u,p):
        t=np.inf; m=p<0
        if m.any(): t=(u[m]/-p[m]).min()
        sp=p.sum()
        if sp>0: t=min(t,(s.c-u.sum())/sp)
        return t

def ball_lmo(U,g,c,r,iters=40):
    """min <g,z>, z∈U, ||z-c||<=r.  z(t)=P_U(c-t g), ||z(t)-c|| tăng theo t -> bisection."""
    z=U.lmo(g)
    if np.linalg.norm(z-c)<=r: return z
    gn=np.linalg.norm(g); lo,hi=0.0,r/gn
    while np.linalg.norm(U.proj(c-hi*g)-c)<=r: lo,hi=hi,hi*2   # hiếm khi cần
    for _ in range(iters):
        m=0.5*(lo+hi)
        if np.linalg.norm(U.proj(c-m*g)-c)<=r: lo=m
        else: hi=m
    return U.proj(c-lo*g)

def br_fw(G,U,u0,L,u_star,tol,max_iter,r=0.05,gamma=1.0,rule='const',kappa=2.0):
    u=np.array(u0,float); uprev=u.copy(); hist=[]; t0=time.perf_counter()
    for k in range(max_iter):
        err=np.linalg.norm(u-u_star)
        if err<=tol: break
        g=G(u)
        rk=r if rule=='const' else max(r,kappa*np.linalg.norm(u-uprev))
        z=ball_lmo(U,g,u,rk); p=z-u; d=-g@p
        if d<=0: break
        th=min(U.theta_bar(u,p), d/(2*L*(p@p)))
        v=u+th*p; gv=G(v); w=gv@(u-v)
        if gv@gv==0: u=v; break
        delta=w/(gv@gv); uprev=u; u=U.proj(u-gamma*delta*gv)
    return u,k,time.perf_counter()-t0,np.linalg.norm(u-u_star)
