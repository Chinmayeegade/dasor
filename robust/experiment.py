import numpy as np
from itertools import combinations,product
from scipy.optimize import linprog
from pathlib import Path
import csv
N=4
Z=((np.arange(16)[:,None] >> np.arange(4)) & 1).astype(float)
PAIRS=list(combinations(range(4),2))
A=np.vstack([np.ones(16),Z.T,*[Z[:,i]*Z[:,j] for i,j in PAIRS]])

def law(a,b,t):
    # t: global shock intensity; all pair intensities b-t; singleton a_i-3b+2t
    p=np.zeros(16);p[0]=1
    rates=[(1<<i,a[i]-3*b+2*t) for i in range(4)] + [((1<<i)|(1<<j),b-t) for i,j in PAIRS]+[(15,t)]
    for mask,r in rates:
        assert r>=-1e-12
        prob=-np.expm1(-max(r,0)); q=p*(1-prob);np.add.at(q,np.arange(16)|mask,p*prob);p=q
    return p

def cvar(p,L,alpha=.95):
    # L shape states x allocations; use descending loss and fractional last atom
    ix=np.argsort(-L,axis=0); ls=np.take_along_axis(L,ix,axis=0); ps=p[ix]; mass=np.minimum(ps,np.maximum(0,1-alpha-(np.cumsum(ps,axis=0)-ps)))
    return np.sum(mass*ls,axis=0)/(1-alpha)

def robust_cvar(L,m,alpha=.95):
    # max tail weighted losses over p,q; (1-alpha)q<=p
    I=np.eye(16); eq=np.vstack([np.hstack([A,np.zeros_like(A)]),np.r_[np.zeros(16),np.ones(16)]])
    opt=linprog(np.r_[np.zeros(16),-L],A_ub=np.hstack([-I,(1-alpha)*I]),b_ub=np.zeros(16),A_eq=eq,b_eq=np.r_[m,1],bounds=(0,None),method='highs')
    assert opt.success,opt.message
    return -opt.fun

def run(a,b,alpha,beta,step=50,cap=1000,robust=True):
    X=np.array([(*x,1000-sum(x)) for x in product(range(0,cap+1,step),repeat=3) if 0<=1000-sum(x)<=cap])
    L=Z@X.T; ps=[law(a,b,t) for t in np.linspace(0,b,21)]; m=A@ps[0]; assert all(np.allclose(A@p,m) for p in ps)
    mean=ps[0]@L; cvs=np.array([cvar(p,L,alpha) for p in ps]); obj=mean+beta*cvs; inds=np.argmin(obj,axis=1)
    if robust:
        rc=np.array([robust_cvar(l,m,alpha) for l in L.T]); ir=np.argmin(mean+beta*rc)
        return X,L,ps,m,mean,cvs,obj,inds,rc,ir
    return X[inds[0]],X[inds[-1]],obj[-1,inds[0]]-obj[-1,inds[-1]],obj[0,inds[-1]]-obj[0,inds[0]],ps[0][-1],ps[-1][-1]

if __name__=='__main__':
    from scipy.optimize import root,brentq
    from scipy.special import softmax
    a=np.array([.13,.14,.17,.24]); b=.04; alpha=.9; beta=1
    X,L,ps,m,mean,cvs,obj,inds,rc,ir=run(a,b,alpha,beta,50,600)
    f=A[1:]; sol=root(lambda theta:f@softmax(theta@f)-m[1:],np.zeros(10)); pmax=softmax(sol.x@f)
    assert sol.success and np.allclose(A@pmax,m,atol=1e-8)
    im=np.argmin(mean+beta*cvar(pmax,L,alpha)); reg=obj-obj.min(1)[:,None]; ig=np.argmin(reg.max(0))
    assert np.all(rc[None,:]>=cvs-1e-7)
    methods={'pair_shock':inds[0],'systemic_shock':inds[-1],'maximum_entropy':im,'full_moment_robust':ir,'family_minimax_regret':ig}
    out=Path(__file__).parent
    with (out/'routing_results.csv').open('w',newline='') as file:
        w=csv.writer(file); w.writerow(['method','A','B','C','D','mean_shortfall','cvar_pair','cvar_systemic','objective_pair','objective_systemic','worst_objective_full_moments','max_regret_21_shock_settings'])
        for name,i in methods.items():w.writerow([name,*X[i],mean[i],cvs[0,i],cvs[-1,i],obj[0,i],obj[-1,i],mean[i]+beta*rc[i],reg[:,i].max()])
    with (out/'shock_sweep.csv').open('w',newline='') as file:
        w=csv.writer(file);w.writerow(['global_shock_fraction','p_all_four',*[name+'_regret' for name in methods]])
        for k,p in enumerate(ps):w.writerow([k/20,p[-1],*[reg[k,i] for i in methods.values()]])
    with (out/'parameter_sensitivity.csv').open('w',newline='') as file:
        w=csv.writer(file);w.writerow(['marginal_hazards','pair_overlap','p_all_four_pair','p_all_four_global','ratio'])
        for aa,bb in [(a,.01),(a,.025),(a,.04),(np.array([.2,.22,.24,.3]),.04)]:
            p,q=law(aa,bb,0)[-1],law(aa,bb,bb)[-1];w.writerow([str(aa),bb,p,q,q/p])
    lo,hi=[linprog(s*Z.prod(1),A_eq=A,b_eq=m,bounds=(0,None),method='highs').fun*s for s in [1,-1]]
    def difference(t,i,j):
        p=law(a,b,t);return (mean[i]+beta*cvar(p,L[:,i:i+1],alpha)[0])-(mean[j]+beta*cvar(p,L[:,j:j+1],alpha)[0])
    print('allocations:',len(X),'full moment range P(all four):',lo,hi)
    print('baseline versus robust break-even:',brentq(lambda t:difference(t,im,ir),0,b)/b)
    print('baseline versus compromise break-even:',brentq(lambda t:difference(t,im,ig),0,b)/b)
    print('all checks passed')
