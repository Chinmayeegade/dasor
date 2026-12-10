"""Additional reproducibility checks: allocation discretization and training-seed sensitivity."""
import numpy as np, pandas as pd
from experiment import ROOT,simulate,allocations,independent,choose,evaluate,loss_matrix,stats

def run():
    d,r=simulate(12000,123); test,_=simulate(50000,456); ind=independent(d,r,321)
    rows=[]
    for step in [100,50]:
        a=allocations(step=step)
        ch={'Independent CVaR':choose(ind,a,1000,1),'Joint CVaR':choose(d,a,1000,1)}
        for row in evaluate(test,a,1000,ch):rows.append(dict(step=step,candidates=len(a),**row))
    pd.DataFrame(rows).to_csv(ROOT/'results/grid_resolution.csv',index=False)
    rows=[];a=allocations()
    for seed in [123,124,125,126,127]:
        x,rx=simulate(12000,seed); ix=independent(x,rx,321)
        ch={'Independent CVaR':choose(ix,a,1000,1),'Joint CVaR':choose(x,a,1000,1)}
        for row in evaluate(test,a,1000,ch):rows.append(dict(train_seed=seed,**row))
    pd.DataFrame(rows).to_csv(ROOT/'results/seed_sensitivity.csv',index=False)
    assert np.array_equal(loss_matrix(np.array([[100,200,300,400]]),np.array([[200,200,200,400]])),[[100]])
    assert stats(np.arange(100).reshape(-1,1),100)['cvar'][0]==97
    assert len(allocations())==1291 and len(allocations(step=100))==206
    assert np.all(loss_matrix(test[:10],a)>=0) and np.all(loss_matrix(test[:10],a)<=1000)
    assert np.array_equal(simulate(100,42)[0],simulate(100,42)[0])
    print('All numerical checks passed.\n',pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':run()
