from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
import pandas as pd
ROOT=Path(__file__).resolve().parent
F=ROOT/'figures'
navy=colors.HexColor('#192c3d'); teal=colors.HexColor('#087f8c'); muted=colors.HexColor('#526273'); pale=colors.HexColor('#e9f1f2')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='Kicker',fontName='Helvetica-Bold',fontSize=9,leading=12,textColor=teal,spaceAfter=10))
styles.add(ParagraphStyle(name='Big',fontName='Helvetica-Bold',fontSize=28,leading=32,textColor=navy,spaceAfter=12))
styles.add(ParagraphStyle(name='Sub',fontName='Helvetica',fontSize=13,leading=18,textColor=muted,spaceAfter=13))
styles.add(ParagraphStyle(name='Head',fontName='Helvetica-Bold',fontSize=17,leading=21,textColor=navy,spaceBefore=6,spaceAfter=6))
styles.add(ParagraphStyle(name='SmallHead',fontName='Helvetica-Bold',fontSize=11,leading=15,textColor=teal,spaceBefore=7,spaceAfter=4))
styles.add(ParagraphStyle(name='BodyX',fontName='Helvetica',fontSize=10,leading=13.3,textColor=navy,spaceAfter=6))
styles.add(ParagraphStyle(name='CaptionX',fontName='Helvetica',fontSize=8.2,leading=10.5,textColor=muted,spaceAfter=6))
styles.add(ParagraphStyle(name='Cell',fontName='Helvetica',fontSize=8.5,leading=11,textColor=navy))
styles.add(ParagraphStyle(name='CellHead',fontName='Helvetica-Bold',fontSize=8.5,leading=11,textColor=colors.white))
styles.add(ParagraphStyle(name='Formula',fontName='Courier',fontSize=10,leading=15,textColor=navy,spaceAfter=8,backColor=pale,borderPadding=8))
S=[]
def p(t,st='BodyX'):S.append(Paragraph(t,styles[st]))
def h(t):p(t,'SmallHead')
def page(num,title):
    if num>1:S.append(PageBreak())
    p(f'DASOR / RESEARCH NOTE / {num:02d}','Kicker');p(title,'Head')
def table(head,rows,widths):
    cells=[[Paragraph(str(v),styles['CellHead']) for v in head]]+[[Paragraph(str(v),styles['Cell']) for v in row] for row in rows]
    t=Table(cells,colWidths=widths,hAlign='LEFT',repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f2f5f6')]),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#d0dbe0'))]));S.append(t);S.append(Spacer(1,9))
def fig(name,caption,w=450,hmax=222):
    from PIL import Image as PI
    x,y=PI.open(F/name).size; ww=min(w,hmax*x/y);S.append(Image(str(F/name),width=ww,height=ww*y/x,hAlign='CENTER'));p(caption,'CaptionX')
# page 1
p('DASOR / INDEPENDENT RESEARCH PROTOTYPE / DECEMBER 2026','Kicker')
p('When does cross-venue liquidity dependence matter?','Big')
p('Dependency-Aware Smart Order Routing (DASOR): a controlled synthetic benchmark of execution risk','Sub')
p('Prepared for Chinmayee Gade | AI-assisted prototype | Not empirical market evidence','CaptionX')
h('Abstract')
p('Fragmented markets may display liquidity that is not independently executable across venues. This note tests whether preserving joint depth scenarios improves a one-shot routing decision when the marginal distributions and risk objective are identical. A four-venue simulator generates 12,000 training and 50,000 held-out scenarios. Enumerating 1,291 allocations, the joint router reduces worst-5% mean shortfall from 618.35 to 609.89 shares (1.37%) versus a conditional-independence benchmark, but raises mean shortfall and reduces complete-fill probability. The apparent gain is sensitive to allocation discretization; overestimating latent dependence can make the joint router worse. The contribution is a controlled, reproducible comparison with explicit negative results, rather than a claim of a new routing algorithm or live-market improvement.')
h('Research question and prior work')
p('ESMA documents ghost liquidity as duplicated quotes that can disappear after execution elsewhere [1]. Subsequent work directly studies duplicated orders and swift cancellations [2]. Cont and Kukanov formulate multi-venue order allocation as stochastic optimization [3]. Rockafellar and Uryasev establish CVaR optimization [4]. DASOR combines these established ideas in a small testbed that isolates one variable: preserving versus destroying within-regime cross-venue dependence. The model is motivated by ghost liquidity but does not directly simulate duplicate-order cancellation or identify market makers.')
h('Hypotheses')
p('<b>H1:</b> Joint scenarios can reduce tail shortfall relative to independent scenarios under a shared risk objective. <b>H2:</b> The effect is sensitive to the feasible allocation grid. <b>H3:</b> A misspecified dependence model can erase or reverse the benefit. These are conditional simulation hypotheses, not empirical claims.')
table(['Reference configuration','Value'],[['Target / per-venue cap','1,000 shares / 600 shares'],['Train / held-out test','12,000 / 50,000 independent scenarios'],['Allocation grid / candidates','50 shares / 1,291'],['Risk objective / stress prevalence','Mean + 1 x CVaR95 / 15%']], [245,245])
# page 2
page(2,'01 / Model and optimization')
h('Synthetic arrival-depth model')
p('For each scenario, sample an observable stress flag R from Bernoulli(p), with p=0.15 at reference. Draw independent standard normals G and Z_i. For A and B, set V_i = sqrt(rho)G + sqrt(1-rho)Z_i; for C and D use the same construction with factor loading sqrt(0.08). Transform V_i through the standard Gaussian CDF. A venue withdraws when its resulting uniform variate falls below its regime-specific withdrawal probability. This preserves each marginal shock probability as rho varies, while A/B share a latent Gaussian correlation rho. A/B to C/D cross-correlations also vary with rho; the sweep is a factor-loading experiment, not an isolated pair-correlation intervention.')
table(['Venue','Live base','Normal withdrawal','Stress withdrawal','Stress depth cut'],[[a,str(b),c,d,str(e)] for a,b,c,d,e in [('A',490,'7.5%','42% ',55),('B',465,'8.5%','42%',55),('C',340,'4.5%','18%',35),('D',320,'5.5%','20%',35)]],[60,91,116,116,107])
p('Live depth = max(0, base + Normal(0,45) - stress depth cut); withdrawn depth is Uniform(0,65). Multiply by exp(-0.025 * latency * venue multiplier), with multipliers 1, 1.3, 1.8, 2.1; round to shares. Reference latency=1 is dimensionless. These parameters are chosen for illustrative behavior, not calibrated to observed markets.')
h('Routing objective')
p('Let x_i denote the requested quantity at venue i and D_i its executable capacity on arrival, all at a common price cap. Under a single simultaneous route, the unfilled quantity is:')
p('L(x,D) = sum_i max(x_i - D_i, 0)<br/>min_x E[L] + lambda * CVaR_0.95(L)<br/>subject to sum_i x_i = Q; 0 &lt;= x_i &lt;= 600','Formula')
p('CVaR95 is the average of the worst 5% of sampled losses (equivalent to empirical expected shortfall at the sample sizes used). The finite allocation grid is exhaustively enumerated; there is no local solver convergence issue. The objective has share units, not monetary costs. Orders cannot reroute after observing fills. Prices, fees and impact are excluded.')
h('Fair counterfactual')
p('The independent baseline permutes each venue column separately <i>within</i> each regime, retaining exact marginal samples and regime proportions while removing most within-regime dependence. The joint policy uses unshuffled training vectors. Both minimize the same objective; neither sees the held-out outcomes. A diagnostic low-depth correlation graph is computed from training observations; the graph is not used to drive optimization.')
# page 3
page(3,'02 / Reference experiment')
p('The optimizer uses training seed 123 and test seed 456, with independent permutation seed 321. Risk weight lambda=1. All reported reference allocations are frozen before scoring the same 50,000 test scenarios. Severe failure means loss &gt;500 shares, not greater than or equal to 500.')
rows=[]
for _,r in pd.read_csv(ROOT/'results/benchmark.csv').iterrows():rows.append([r.policy,r.allocation.replace(' ',''),f'{r["mean"]:.2f}',f'{r.cvar:.2f}',f'{100*r.severe:.2f}%',f'{100*r.full:.2f}%'])
table(['Policy','Allocation A/B/C/D','Mean','CVaR95','Severe','Full fill'],rows,[115,112,65,70,64,64])
fig('linkedin_result.png','Figure 1. Identical risk objective and marginal training samples; held-out results in shares. Joint routing lowers worst-tail loss but increases mean loss.',hmax=190)
h('Interpretation')
p('Joint routing shifts 50 shares from B to C. Tail loss declines by 8.46 shares (1.37%); mean loss increases by 4.16 shares (4.48%). Full-fill probability declines by 15.79 percentage points and severe failure increases by 0.21 percentage points. A paired bootstrap over 300 resamples of the held-out scenario rows gives a percentile 95% interval of [7.31, 9.57] shares for the tail-loss reduction. This interval is conditional on fixed fitted policies and the simulator; it does not cover model uncertainty or real markets.')
p('Equal split matches the independent CVaR decision on the refined grid. The mean-only policy achieves slightly lower mean loss but worse CVaR. A 50% mixture of joint and shuffled training vectors selects the same equal split. The joint optimizer is not universally superior: its CVaR improvement is small and comes at a substantial fill-rate cost.')
# page 4
page(4,'03 / Sensitivity and falsification')
fig('linkedin_failure_modes.png','Figure 2. Grid resolution changes the measured effect. Training under perfect latent dependence while the test rho is 0.8 reverses the benefit.',hmax=170)
h('Grid resolution and dependence misspecification')
p('At 100-share increments (206 allocations), the joint router reduces CVaR from 628.25 to 606.94, a 3.39% improvement. At 50-share increments, the same comparison yields only 1.37%. The coarser grid excludes equal split. This is a methodological warning, not a claim about an exchange tick or lot-size rule. In the fixed-reference test, training with rho in [0,0.4] gives the same equal split, whereas rho in [0.5,0.9] gives the reference joint allocation (tested in 0.1 increments). At assumed rho=1.0, test CVaR becomes 626.65, above the independent baseline of 618.35. This is a simulated calibration failure, not an estimated market threshold.')
fig('correlation_sweep.png','Figure 3. Refit at each synthetic factor loading (8,000 training; 20,000 test). Policies coincide at low settings and diverge as dependence increases.',hmax=150)
p('Five training seeds (123-127) select identical reference allocations for both policies. This check does not validate the assumed depth distribution. A separate fixed-policy stress-prevalence sweep (5%-70%) and risk-weight frontier are included in the repository; CVaR improvement persists in those five stress settings, but full-fill rates remain worse for the joint router. The offline dashboard uses a coarser grid and smaller independent experiments.')
# page 5
page(5,'04 / Limitations and empirical research plan')
fig('dependency_heatmap.png','Figure 4. Training low-depth indicator correlation (threshold = pooled 15th percentile per venue). A/B co-movement is evident, but correlations are neither causal nor maker identities.',hmax=145)
h('What this prototype does not establish')
p('The synthetic factor deliberately creates dependencies; no real order-book evidence was used. Scenarios are iid within a regime mixture rather than temporal event sequences. The graph is static per regime, not a learned dynamic network. Neither cancellation dynamics, duplicated order inventory, queue priority, market impact, executable price differences, transaction fees, order acknowledgement latency nor adaptive child-order routing is modelled. The objective does not measure P&amp;L or best execution. The 50-share grid remains a discretization. Results are selected from one synthetic setup and do not establish a novel algorithm, causal explanation, or out-of-sample market advantage.')
h('Next empirical test')
p('Collect synchronized multi-venue events for one instrument and side; reconstruct books with sequence checks and local receive times, align executable depth under a common limit price and route horizon, and separate days chronologically with an embargo. Estimate co-withdrawals using only past information, compare against the same-marginal baseline, and test costs, stale quotes, stress transitions and multiple instruments. Use block bootstrap or day-level uncertainty intervals. Tardis offers first-of-month crypto data samples [5]; crypto would be a separate validation domain, not evidence for US equity venues. The supplied CSV adapter accepts prepared arrival-depth rows; it is not a raw event-replay engine.')
h('References')
for x in ['[1] ESMA (2020). Cross-Venue Liquidity Provision: High Frequency Trading and Ghost Liquidity. WP 2020-04. <link href="https://www.esma.europa.eu/document/esma-working-paper-hft-and-ghost-liquidity" color="#087f8c">ESMA document</link>.','[2] Duplicated Orders, Swift Cancellations, and Fast Market Making in Fragmented Markets. Management Science. <link href="https://doi.org/10.1287/mnsc.2023.01789" color="#087f8c">doi:10.1287/mnsc.2023.01789</link>.','[3] Cont, R. and Kukanov, A. (2017). Optimal Order Placement in Limit Order Markets. Quantitative Finance 17(1), 21-39. <link href="https://doi.org/10.1080/14697688.2016.1190030" color="#087f8c">doi:10.1080/14697688.2016.1190030</link>.','[4] Rockafellar, R.T. and Uryasev, S. (2000). Optimization of Conditional Value-at-Risk. Journal of Risk. <link href="https://doi.org/10.21314/jor.2000.038" color="#087f8c">doi:10.21314/jor.2000.038</link>.','[5] Tardis.dev. Downloadable CSV files API reference. <link href="https://docs.tardis.dev/downloadable-csv-files/api" color="#087f8c">Documentation</link>.']:p(x,'CaptionX')
def footer(c,doc):
    c.setStrokeColor(colors.HexColor('#d0dbe0'));c.line(61,43,551,43);c.setFont('Helvetica',8);c.setFillColor(muted);c.drawString(61,28,'DASOR  /  Synthetic research prototype');c.drawRightString(551,28,f'{doc.page:02d}')
SimpleDocTemplate(str(ROOT/'report.pdf'),pagesize=letter,rightMargin=61,leftMargin=61,topMargin=44,bottomMargin=54,title='DASOR | Cross-venue liquidity dependency',author='AI-assisted research prototype prepared for Chinmayee Gade').build(S,onFirstPage=footer,onLaterPages=footer)
