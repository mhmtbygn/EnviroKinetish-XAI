"""Retrospective disjoint calibration on archived day-100 forecasts; no new field data.
Run from package root: python -m experiments.exp_u_temporal_audit.
The NPZ contains the supplied tracer cache's observations and day-100 predictions.
"""
from pathlib import Path
import numpy as np
import pandas as pd


def run(root=Path('.')):
    root=Path(root); out=root/'results/tables_v11'
    data=np.load(root/'results/cache/tracer_observed_predictions.npz',allow_pickle=False)
    t,c=data['t'],data['c']; fit=t<=100; cal=(t>100)&(t<=110); test=t>110
    pred={k.rsplit('|',1)[0]:data[k] for k in data.files if k.endswith('|cal100') and np.isfinite(data[k]).all()}
    # Shared AR(1) transformation estimated from training residuals only. This
    # is a diagnostic score of archived LS fits, not maximum-likelihood AIC.
    rhos=[]
    for yh in pred.values():
        e=(c-yh)[fit]; e=e-e.mean(); rhos.append(np.dot(e[:-1],e[1:])/max(np.dot(e,e),1e-30))
    rho=float(np.clip(np.median(rhos),0,.999))
    bg=float(pd.read_csv(root/'results/tables/exp_f_tracer_data_summary.csv',index_col=0).loc['background_sd'].iloc[0])
    rows=[]; intervals={}
    def score(name,yh,lo,hi,method,n,rank=np.nan):
        y=c[test]; l=lo[test]; h=hi[test]; err=(yh-c)[test]
        return dict(model=name,method=method,n_fit=int(fit.sum()),n_cal=int(cal.sum()),n_test=int(test.sum()),n_blocks=n,common_AR1_rho=rho,training_innovation_rmse=rank,cal_RMSE=float(np.sqrt(np.mean((yh[cal]-c[cal])**2))),test_RMSE=float(np.sqrt(np.mean(err**2))),coverage=float(np.mean((y>=l)&(y<=h))),width=float(np.mean(h-l)),winkler=float(np.mean(h-l+40*np.maximum(l-y,0)+40*np.maximum(y-h,0))))
    for name,yh in pred.items():
        e=(c-yh)[fit]; rank=float(np.sqrt(np.mean((e[1:]-rho*e[:-1])**2)))
        scale=np.abs(yh)+bg; residual=np.abs(c-yh)/scale
        # Fixed half-day blocks anchored at the boundary, excluding partial blocks.
        ids=np.floor((t[cal]-100)*2).astype(int); ids=np.minimum(ids,19)
        vals=np.array([residual[cal][ids==k].max() for k in range(20) if np.sum(ids==k)>=23]); n=len(vals)
        k=int(np.ceil((n+1)*.95)); q=np.sort(vals)[k-1] if k<=n else np.inf
        lo=yh-q*scale; hi=yh+q*scale; intervals[name]=(lo,hi)
        rows.append(score(name,yh,lo,hi,'disjoint half-day block',n,rank))
    # Select four by disjoint calibration RMSE; diagnostic envelope, not a
    # distribution-free confidence interval. Test labels never select models.
    top=sorted(pred,key=lambda name:np.mean((pred[name][cal]-c[cal])**2))[:4]
    yh=np.mean([pred[k] for k in top],axis=0); lo=np.min([intervals[k][0] for k in top],axis=0); hi=np.max([intervals[k][1] for k in top],axis=0)
    rows.append(score(' | '.join(top),yh,lo,hi,'calibration-ranked structural envelope',n))
    df=pd.DataFrame(rows); df.to_csv(out/'exp_u_disjoint_calibration.csv',index=False)
    blocks=[]
    for name,yh in pred.items():
        for a,b in [(110,120),(120,140),(140,165)]:
            m=(t>a)&(t<=b); blocks.append(dict(model=name,start_exclusive=a,end_inclusive=b,n=int(m.sum()),RMSE=float(np.sqrt(np.mean((yh[m]-c[m])**2)))))
    pd.DataFrame(blocks).to_csv(out/'exp_u_temporal_blocks.csv',index=False)
    return df

if __name__=='__main__':
    print(run().to_string(index=False))
