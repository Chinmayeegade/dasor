"""Optional benchmark for already synchronized depth observations; no real data bundled."""
import argparse,json
import numpy as np,pandas as pd
from experiment import allocations,independent,choose,evaluate

def benchmark(path,quantity,embargo):
    df=pd.read_csv(path);df['timestamp']=pd.to_datetime(df.timestamp,utc=True,errors='raise');df=df.sort_values('timestamp')
    if df.timestamp.duplicated().any():raise ValueError('Expected one synchronized row per timestamp')
    v=df[['A','B','C','D']].to_numpy(dtype=float)
    if not np.isfinite(v).all() or np.any(v<0) or np.any(v!=np.floor(v)):raise ValueError('Depths must be finite nonnegative integer shares')
    if not df.stress.isin([0,1]).all():raise ValueError('stress must be 0 or 1')
    cut=df.timestamp.iloc[int(.7*len(df))];tr=df.timestamp<cut-pd.Timedelta(seconds=embargo);te=df.timestamp>=cut
    if min(tr.sum(),te.sum())<200:raise ValueError('At least 200 observations per partition needed; much more recommended')
    a=allocations(quantity)
    if not len(a):raise ValueError('No feasible allocation for quantity; use multiples of 50 up to 2400')
    # Prevent int16 overflow; depths beyond order size cannot affect the benchmark.
    v=np.minimum(v,quantity).astype(np.int16);r=df.stress.to_numpy(dtype=bool)
    x=v[tr]; y=v[te]; ix=independent(x,r[tr],321)
    ch={'Independent CVaR':choose(ix,a,quantity,1),'Joint CVaR':choose(x,a,quantity,1)}
    return dict(note='Prepared depth proxy, not realized fills',train=int(tr.sum()),test=int(te.sum()),cut=str(cut),embargo_seconds=embargo,results=evaluate(y,a,quantity,ch))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--quantity',type=int,default=1000);p.add_argument('--embargo-seconds',type=float,default=1);a=p.parse_args()
    print(json.dumps(benchmark(a.csv,a.quantity,a.embargo_seconds),indent=2))
