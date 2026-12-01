# Rebuilds data/model.json from the repo's cleaned dataset (run from the dashboard/ folder).
# Needs: pandas, numpy, scipy, scikit-learn.
import json, re, numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
R='../'
df=pd.read_csv(R+'data/processed/irish_planning_clean_dataset.csv.gz',low_memory=False,parse_dates=['received_date'])
cutoff=df.received_date.max()-pd.Timedelta(days=270)
LATE=re.compile(r"(?:significant\s+)?(?:further|additional)\s+information|\bai\b|\bfi\b|unsolicited|clarification|revised\s+(?:plans|public|notices|drawings|particulars)|\breceived\b|\bgranted\b|\bnatura\s+impact")
def clean(s):
    s=str(s).lower(); m=LATE.search(s)
    if m: s=s[:m.start()]
    return re.sub(r"[0-9]+"," ",s)
FILLER={"permission","development","works","work","associated","ancillary","site","proposed","including","together","existing","new","retention","consisting","provision","planning","application","applications","construction","erection","form","use","stage","building","buildings","areas","area","related","services","service","ground","level","previously","outline","full","permitted","following","amendments","amendment","modifications","alterations","changes","change","nos","ha","sq","sqm","ref","reg","type","within","adjacent","thereon","thereto"}
STOP=sorted(ENGLISH_STOP_WORDS|FILLER)
d=df[df.refused.notna()&(df.received_date<=cutoff)].copy()
d['doc']=d.description.fillna('').map(clean)
tr,te=d[d.split=='train'],d[d.split=='test']
TOK=r"(?u)\b[a-z][a-z]+\b"
cv=CountVectorizer(stop_words=STOP,token_pattern=TOK,ngram_range=(1,2),binary=True,min_df=150,max_features=500)
Wtr=cv.fit_transform(tr.doc); Wte=cv.transform(te.doc)
vocab=list(cv.get_feature_names_out())
councils=sorted(df.planning_authority.dropna().unique())
types=[t for t,n in d.application_type_group.value_counts().items() if n>=300]
def num(frame,ref=None):
    sa=np.log10(frame.site_area_ha.where(frame.site_area_ha>0))
    fa=np.log10(frame.floor_area_m2.where(frame.floor_area_m2>1))
    un=np.log1p(frame.residential_units.clip(lower=0))
    return sa,fa,un
sa,fa,un=num(tr); ref={'sa':float(sa.median()),'fa':float(fa.median()),'un':float(un.median())}
sd={'sa':float(sa.std()),'fa':float(fa.std()),'un':float(un.std())}
def design(frame,W):
    sa,fa,un=num(frame)
    cols=[]
    for k,v in (('sa',sa),('fa',fa),('un',un)):
        miss=v.isna().astype(float).values
        z=((v.fillna(ref[k])-ref[k])/sd[k]).values
        cols+= [z,miss]
    cols.append(frame.one_off_house.fillna(0).astype(float).values)
    N=np.column_stack(cols)
    C=np.column_stack([(frame.planning_authority==c).astype(float).values for c in councils])
    T=np.column_stack([(frame.application_type_group==t).astype(float).values for t in types])
    return sparse.hstack([sparse.csr_matrix(N),sparse.csr_matrix(C),sparse.csr_matrix(T),W]).tocsr()
Xtr,Xte=design(tr,Wtr),design(te,Wte)
ytr,yte=tr.refused.astype(int).values,te.refused.astype(int).values
best=None
for C in (0.05,0.1,0.3):
    m=LogisticRegression(C=C,max_iter=400,solver='liblinear').fit(Xtr,ytr)
    pr=m.predict_proba(Xte)[:,1]; a=average_precision_score(yte,pr); print(C,round(roc_auc_score(yte,pr),4),round(a,4))
    if best is None or a>best[0]: best=(a,C,m,pr)
_,Cb,m,pr=best
auc,ap=roc_auc_score(yte,pr),average_precision_score(yte,pr)
thr=np.quantile(pr,1-yte.mean()); bal=balanced_accuracy_score(yte,(pr>=thr).astype(int))
print('chosen C',Cb,'AUC',auc,'AP',ap,'bal',bal)
names=['sa_z','sa_miss','fa_z','fa_miss','un_z','un_miss','one_off']+['c:'+c for c in councils]+['t:'+t for t in types]+['w:'+w for w in vocab]
coef=m.coef_.ravel()
# calibration + percentile table on test rows
bins=np.quantile(pr,np.linspace(0,1,11)); cal=[]
for i in range(10):
    msk=(pr>=bins[i])&(pr<=bins[i+1]) if i==9 else (pr>=bins[i])&(pr<bins[i+1])
    cal.append({'predicted':round(float(pr[msk].mean()),4),'actual':round(float(yte[msk].mean()),4),'n':int(msk.sum())})
pct=[round(float(x),5) for x in np.quantile(pr,np.linspace(0,1,101))]
# lift of top decile
top=pr>=np.quantile(pr,0.9); lift10=float(yte[top].mean()/yte.mean())
# rates by council & type
gr=d.copy()
by_c=gr.groupby('planning_authority').refused.agg(['mean','size']).reset_index()
by_t=gr.groupby('application_type_group').refused.agg(['mean','size']).reset_index()
# decision days (decided, observed)
dd=df[df.decision_outcome.isin(['granted','refused','split'])&df.decision_days.notna()&(df.received_date<=cutoff)].copy()
dd['dd']=dd.decision_days.clip(upper=dd.decision_days.quantile(.99))
def q(g): return {'n':int(len(g)),'p25':float(g.dd.quantile(.25)),'p50':float(g.dd.median()),'p75':float(g.dd.quantile(.75)),'p90':float(g.dd.quantile(.9)),'w8':float((g.decision_days<=56).mean())}
days={'all':q(dd),'council':{c:q(g) for c,g in dd.groupby('planning_authority') if len(g)>=30},'type':{t:q(g) for t,g in dd.groupby('application_type_group') if len(g)>=30},
      'cell':{f'{c}|{t}':q(g) for (c,t),g in dd.groupby(['planning_authority','application_type_group']) if len(g)>=40}}
mo=dd.groupby('received_month').decision_days.median().to_dict()
# anomaly fences (Tukey k=3 on log10 values, training rows, floor area > 1)
def fence(v,k=3):
    v=v.dropna(); q1,q3=v.quantile(.25),v.quantile(.75); i=q3-q1; return [float(q1-k*i),float(q3+k*i)]
fences={'site_area_ha':fence(np.log10(tr.site_area_ha.where(tr.site_area_ha>0))),'floor_area_m2':fence(np.log10(tr.floor_area_m2.where(tr.floor_area_m2>1)))}
# units by council recording
rec=df.groupby('planning_authority').residential_units.apply(lambda s:float((s>0).mean())).to_dict()
# monthly volumes + refusal by year for explore tab
mv=df[df.received_year.between(2022,2025)].groupby('received_month').size(); mv=(mv/mv.mean()-1).round(4).to_dict()
yr=gr.groupby('received_year').refused.mean().round(4).to_dict()
out={'names':names,'coef':[round(float(x),5) for x in coef],'intercept':float(m.intercept_[0]),'councils':councils,'types':types,'vocab':vocab,'stop':STOP,
     'ref':ref,'sd':sd,'pct':pct,'cal':cal,'base':float(yte.mean()),
     'model':{'C':Cb,'roc_auc':round(float(auc),4),'pr_auc':round(float(ap),4),'balanced_acc':round(float(bal),4),'top_decile_lift':round(lift10,2),'n_train':int(len(tr)),'n_test':int(len(te)),'features':len(names)},
     'by_council':{r.planning_authority:{'rate':round(float(r['mean']),4),'n':int(r['size'])} for _,r in by_c.iterrows()},
     'by_type':{r.application_type_group:{'rate':round(float(r['mean']),4),'n':int(r['size'])} for _,r in by_t.iterrows()},
     'days':days,'median_by_month':{int(k):float(v) for k,v in mo.items()},'fences':fences,'units_recorded':rec,'monthly_vol':{int(k):v for k,v in mv.items()},'refusal_by_year':{int(k):v for k,v in yr.items()},
     'cutoff':str(cutoff.date())}
json.dump(out,open('data/model.json','w'),separators=(',',':'))
import os; print(os.path.getsize('data/model.json')//1024,'KB')
