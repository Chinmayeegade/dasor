"""Build publication graphic from measured CSV outputs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=ROOT/'figures';r=pd.read_csv(ROOT/'results/grid_resolution.csv');m=pd.read_csv(ROOT/'results/misspecification.csv');b=pd.read_csv(ROOT/'results/benchmark.csv'); vals=[]
for step in [100,50]:
    v=r[r.step==step].cvar.to_numpy();vals.append((v[0]-v[1])/v[0]*100)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'});fig,axs=plt.subplots(1,2,figsize=(12,6),gridspec_kw={'width_ratios':[1,1.2]});fig.patch.set_facecolor('white')
a=axs[0];bars=a.bar(['100-share grid\n206 candidates','50-share grid\n1,291 candidates'],vals,color=['#a3b6c7','#087f8c'],width=.62);a.bar_label(bars,labels=[f'{x:.2f}%' for x in vals],padding=5,fontsize=14,weight='bold');a.set_ylim(0,4.5);a.set_ylabel('Reduction in CVaR95 (%)');a.set_title('01  |  Grid refinement',loc='left',weight='bold');a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
a=axs[1];names=['Independent\nbaseline','Joint: correct\nρ = 0.8','Joint: assumed\nρ = 1.0'];v=[b.iloc[0].cvar,b.iloc[1].cvar,m.iloc[-1].cvar];bars=a.bar(names,v,color=['#a3b6c7','#087f8c','#b86a38'],width=.62);a.bar_label(bars,labels=[f'{x:.1f}' for x in v],padding=4,fontsize=12,weight='bold');a.set_ylim(0,750);a.set_ylabel('CVaR95 (unfilled shares)');a.set_title('02  |  Dependence misspecification',loc='left',weight='bold');a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
fig.suptitle('DASOR | When more information does not guarantee better execution',x=.06,ha='left',weight='bold',fontsize=18,y=.97);fig.text(.06,.90,'A controlled synthetic experiment with identical risk objectives',color='#526273',fontsize=12);fig.text(.06,.035,'12,000 training / 50,000 held-out scenarios • 1,000-share target • Synthetic, not live-market results',color='#526273',fontsize=10);fig.tight_layout(rect=[.04,.08,.99,.87]);fig.savefig(p/'linkedin_failure_modes.png',dpi=180,bbox_inches='tight');plt.close(fig)
