"""DASOR: reproducible synthetic cross-venue execution-risk benchmark.
No exchange data, trading connections or inferred maker identities are used.
"""
import argparse, json, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
ALPHA=.95
VENUES=['A','B','C','D']

def simulate(n, seed, rho=.8, stress=.15, latency=1.):
    """A/B share a Gaussian shock; C/D mostly independent. Stress is observable.
    rho is a latent Gaussian correlation, not observed liquidity correlation.
    Capacity is executable shares at arrival under a stylized latency haircut.
    """
    rng=np.random.default_rng(seed)
    r=rng.random(n)<stress
    z=rng.standard_normal((n,4)); g=rng.standard_normal(n)
    # preserve N(0,1) marginals across dependence settings
    z[:,:2]=np.sqrt(rho)*g[:,None]+np.sqrt(1-rho)*z[:,:2]
    z[:,2:]=np.sqrt(.08)*g[:,None]+np.sqrt(.92)*z[:,2:]
    u=ndtr(z)
    p=np.where(r[:,None],np.array([.42,.42,.18,.20]),np.array([.075,.085,.045,.055]))
    base=np.array([490,465,340,320]); noise=rng.normal(0,45,(n,4))
    live=np.maximum(0,base+noise- r[:,None]*np.array([55,55,35,35]))
    dead=rng.uniform(0,65,(n,4))
    d=np.where(u<p,dead,live)
    d*=np.exp(-.025*latency*np.array([1.,1.3,1.8,2.1]))
    return np.round(d).astype(np.int16),r

def allocations(q=1000, step=50, cap=600):
    assert q%step==0 and cap%step==0
    return np.array([a for a in itertools.product(range(0,cap+1,step),repeat=4) if sum(a)==q],dtype=np.int16)

def independent(d,r,seed):
    """Destroy within-regime dependence while exactly retaining empirical marginals."""
    rng=np.random.default_rng(seed); out=d.copy()
    for regime in (False,True):
        ix=np.flatnonzero(r==regime)
        for j in range(4): out[ix,j]=rng.permutation(d[ix,j])
    return out

def graph(d,r):
    # observed low-depth indicators: each venue's pooled 15th percentile threshold
    threshold=np.quantile(d,.15,axis=0)
    low=d<=threshold
    return {name:np.corrcoef(low[r==v].astype(float),rowvar=False) for name,v in [('normal',False),('stress',True)]}

def loss_matrix(d,a):
    # vectorized exact fill at a single decision, no adaptive re-routing
    loss=np.zeros((len(d),len(a)),dtype=np.int16)
    for i in range(4): loss+=np.maximum(a[None,:,i]-d[:,None,i],0)
    return loss

def stats(loss,q):
    k=max(1,int(np.ceil(len(loss)*(1-ALPHA)-1e-9)))
    tail=np.partition(loss,len(loss)-k,axis=0)[-k:]
    return dict(mean=loss.mean(axis=0),cvar=tail.mean(axis=0),severe=(loss>q/2).mean(axis=0),full=(loss==0).mean(axis=0))

def choose(d,a,q,lam):
    s=stats(loss_matrix(d,a),q); return int(np.argmin(s['mean']+lam*s['cvar']))

def evaluate(d,a,q,chosen):
    s=stats(loss_matrix(d,a[np.array(list(chosen.values()))]),q)
    return [dict(policy=name,allocation=a[idx].tolist(),**{k:float(v[j]) for k,v in s.items()}) for j,(name,idx) in enumerate(chosen.items())]

def mix(d,ind,weight,seed):
    rng=np.random.default_rng(seed); return np.where((rng.random(len(d))<weight)[:,None],d,ind)

def run():
    R=ROOT/'results'; F=ROOT/'figures'; R.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
    q=1000;a=allocations(q); lam=1.; ntrain=12000; ntest=50000
    d,r=simulate(ntrain,123,.8,.15); test,rt=simulate(ntest,456,.8,.15)
    ind=independent(d,r,321)
    assert all(np.array_equal(np.sort(ind[r==v],axis=0),np.sort(d[r==v],axis=0)) for v in [False,True])
    assert np.all(a.sum(1)==q) and np.all(a>=0) and np.all(a<=600)
    # equal split is feasible on the same allocation grid
    chosen={'Independent CVaR':choose(ind,a,q,lam),'Joint CVaR':choose(d,a,q,lam),'Joint mean only':choose(d,a,q,0),'50% shrinkage CVaR':choose(mix(d,ind,.5,911),a,q,lam)}
    rows=evaluate(test,a,q,chosen)
    eq=stats(loss_matrix(test,np.array([[250]*4])),q)
    rows.append(dict(policy='Equal split',allocation=[250]*4,**{k:float(v[0]) for k,v in eq.items()}))
    # paired bootstrap CI for tail-risk difference on fixed held-out losses
    losses=loss_matrix(test,a[[chosen['Independent CVaR'],chosen['Joint CVaR']]])
    rng=np.random.default_rng(999); diffs=[]
    for _ in range(300):
        m=stats(losses[rng.integers(0,len(test),len(test))],q);diffs.append(float(m['cvar'][0]-m['cvar'][1]))
    ci=np.quantile(diffs,[.025,.975]).tolist()
    # dependence sweep: independently train/test at each latent rho; matching marginals
    sweep=[]
    for rho in np.linspace(0,1,11):
        x,rx=simulate(8000,123,float(rho),.15); y,ry=simulate(20000,456,float(rho),.15)
        ix=independent(x,rx,321); ch={'Independent CVaR':choose(ix,a,q,lam),'Joint CVaR':choose(x,a,q,lam)}
        for row in evaluate(y,a,q,ch): sweep.append(dict(rho=float(rho),**row))
    # dependence misspecification: train once on different assumed rho; evaluate identical test
    miss=[]
    for rho in np.linspace(0,1,11):
        x,rx=simulate(ntrain,123,float(rho),.15)
        ch={'Joint CVaR':choose(x,a,q,lam)}
        miss.append(dict(assumed_rho=float(rho),**evaluate(test,a,q,ch)[0]))
    # regime distribution shift: hold policies fixed, evaluate stress shares
    shift=[]
    for p in [.05,.15,.30,.50,.70]:
        y,ry=simulate(20000,456,.8,p)
        for row in evaluate(y,a,q,chosen):shift.append(dict(stress=float(p),**row))
    # efficient risk frontier: same held-out test, no test tuning
    frontier=[]
    for l in [0,.1,.25,.5,.75,1,1.5,2,3,5,10]:
        ch={'Independent CVaR':choose(ind,a,q,l),'Joint CVaR':choose(d,a,q,l)}
        for row in evaluate(test,a,q,ch):frontier.append(dict(lam=l,**row))
    # latency and quantity sensitivity: re-fit both policies in each synthetic setting
    grid=[]
    for qq in [600,800,1000,1200,1400]:
        aa=allocations(qq,step=100)
        for rho in [0,.2,.4,.6,.8,1.]:
            for latency in [0,1,3]:
                x,rx=simulate(3000,123,rho,.15,latency);y,ry=simulate(6000,456,rho,.15,latency); ix=independent(x,rx,321)
                # precompute train losses and test metrics once per scenario
                sj=stats(loss_matrix(x,aa),qq);si=stats(loss_matrix(ix,aa),qq);st=stats(loss_matrix(y,aa),qq)
                for l in [0,.5,1,2,5]:
                    for name,s in [('Independent CVaR',si),('Joint CVaR',sj)]:
                        j=int(np.argmin(s['mean']+l*s['cvar']))
                        grid.append(dict(q=qq,rho=rho,latency=latency,lam=l,policy=name,allocation=aa[j].tolist(),**{k:float(v[j]) for k,v in st.items()}))
    graphs={k:v.tolist() for k,v in graph(d,r).items()}
    meta=dict(seed_train=123,seed_test=456,train=ntrain,test=ntest,allocations=len(a),q=q,lambda_=lam,rho=.8,stress=.15,alpha=ALPHA,bootstrap_reps=300,tail_reduction_ci_shares=ci,graph=graphs,main=rows)
    for name,data in [('benchmark',rows),('correlation_sweep',sweep),('misspecification',miss),('stress_shift',shift),('frontier',frontier),('dashboard_grid',grid)]:pd.DataFrame(data).to_csv(R/f'{name}.csv',index=False)
    (R/'summary.json').write_text(json.dumps(meta,indent=2));(R/'dashboard_grid.json').write_text(json.dumps(grid))
    plot(meta,sweep,miss,shift,frontier,F)
    print(json.dumps(meta,indent=2));return meta

def plot(meta,sweep,miss,shift,frontier,F):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    colors={'Independent CVaR':'#b86a38','Joint CVaR':'#087f8c','Joint mean only':'#7e8796','50% shrinkage CVaR':'#576caa','Equal split':'#b1b7c2'}
    def save(name):plt.tight_layout();plt.savefig(F/name,dpi=180,bbox_inches='tight',facecolor='white');plt.close()
    def lines(data,x,y,xlab,ylab,title,name):
        df=pd.DataFrame(data);plt.figure(figsize=(7.5,4.2))
        for p,g in df.groupby('policy',sort=False):plt.plot(g[x],g[y],marker='o',label=p,color=colors[p],linewidth=2)
        plt.xlabel(xlab);plt.ylabel(ylab);plt.title(title,loc='left',weight='bold');plt.grid(alpha=.2);plt.legend(frameon=False);save(name)
    lines(sweep,'rho','cvar','Latent A/B Gaussian correlation','CVaR95 (unfilled shares)','Does dependence awareness reduce tail loss?','correlation_sweep.png')
    lines(shift,'stress','cvar','Test stress-regime probability','CVaR95 (unfilled shares)','Fixed policies under regime shift','stress_shift.png')
    lines(frontier,'mean','cvar','Mean unfilled shares','CVaR95 (unfilled shares)','Held-out execution risk frontier','risk_frontier.png')
    plt.figure(figsize=(7.5,4.2));df=pd.DataFrame(miss);plt.plot(df.assumed_rho,df.cvar,marker='o',color=colors['Joint CVaR'],lw=2,label='Joint optimizer');plt.axhline(meta['main'][0]['cvar'],ls='--',color=colors['Independent CVaR'],label='Independent baseline');plt.axvline(.8,ls=':',color='grey',label='Test latent correlation');plt.xlabel('Assumed training correlation');plt.ylabel('Test CVaR95 (unfilled shares)');plt.title('Sensitivity to a misspecified dependence model',loc='left',weight='bold');plt.grid(alpha=.2);plt.legend(frameon=False);save('misspecification.png')
    fig,axs=plt.subplots(1,2,figsize=(7.5,3.8),layout='constrained')
    for ax,(reg,m) in zip(axs,meta['graph'].items()):
        im=ax.imshow(m,vmin=-1,vmax=1,cmap='RdBu_r');ax.set_xticks(range(4),VENUES);ax.set_yticks(range(4),VENUES);ax.set_title(reg.title())
        for i in range(4):
            for j in range(4):ax.text(j,i,f'{m[i][j]:.2f}',ha='center',va='center',color='white' if abs(m[i][j])>.65 else '#17263a')
    fig.colorbar(im,ax=axs,shrink=.75,label='Low-depth indicator correlation');fig.suptitle('Observed liquidity dependency graph',weight='bold');fig.savefig(F/'dependency_heatmap.png',dpi=180,bbox_inches='tight');plt.close()
    # single LinkedIn-ready figure using real computed results
    m=meta['main'];p=m[0];j=m[1];fig,ax=plt.subplots(figsize=(10,5.7));x=np.arange(2);w=.32
    for z,off in [(p,-w/2),(j,w/2)]:
        vals=[z['mean'],z['cvar']];bars=ax.bar(x+off,vals,w,label=z['policy'],color=colors[z['policy']]);ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=12)
    ax.set_xticks(x,['Mean shortfall','Worst 5% average shortfall']);ax.set_ylabel('Unfilled shares');ax.set_ylim(0,max(p['cvar'],j['cvar'])*1.3);ax.legend(frameon=False,loc='upper left');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.set_title('DASOR | Same marginals, different routing decisions',loc='left',fontsize=17,weight='bold',pad=18);fig.text(.12,.02,'Synthetic benchmark • 50,000 held-out scenarios • 1,000-share order • identical risk objective',fontsize=10,color='#526273');fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(F/'linkedin_result.png',dpi=180,bbox_inches='tight',facecolor='white');plt.close()

if __name__=='__main__':run()
