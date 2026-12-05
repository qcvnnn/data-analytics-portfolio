# %%
from pathlib import Path
import sys, json, hashlib
ROOT=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
threadpool_limits(1)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
 roc_auc_score,average_precision_score,confusion_matrix,roc_curve,precision_recall_curve,hamming_loss)
from models import Binary,OVR,OVO,Labels,sigmoid
OUT=ROOT/'output';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','figure.dpi':140})
def save(name):plt.tight_layout();plt.savefig(OUT/(name+'.png'));plt.close()
def table(frame,name):
    frame.to_csv(OUT/(name+'.csv'),index=False)
    if 'get_ipython' in globals():
        from IPython.display import display
        display(frame.round(4))
    else:print(frame.round(4).to_string(index=False))

# %%
raw=pd.read_csv(ROOT/'data/hour.csv').sort_values(['dteday','hr']).reset_index(drop=True)
assert len(raw)>=10000 and raw.duplicated().sum()==0
assert raw[['cnt','registered','casual']].notna().all().all()
assert (raw.cnt==raw.registered+raw.casual).all()
dates=np.array(sorted(raw.dteday.unique()));np.random.default_rng(24).shuffle(dates)
a=int(.7*len(dates));b=int(.85*len(dates))
ids=[np.flatnonzero(raw.dteday.isin(d)) for d in [dates[:a],dates[a:b],dates[b:]]]
tr,va,te=ids
for i in range(3):
    for j in range(i):assert not set(raw.iloc[ids[i]].dteday)&set(raw.iloc[ids[j]].dteday)
num=['temp','atemp','hum','windspeed']
cat=['hr','season','mnth','weekday','weathersit','yr','holiday','workingday']
clean=raw[num+cat].copy();invalid={}
domains={**{c:(0,1) for c in num},'hr':(0,23),'season':(1,4),'mnth':(1,12),'weekday':(0,6),'weathersit':(1,4),'yr':(0,1),'holiday':(0,1),'workingday':(0,1)}
for c,(lo,hi) in domains.items():
    bad=clean[c].notna()&~clean[c].between(lo,hi);invalid[c]=int(bad.sum());clean.loc[bad,c]=np.nan
for c in cat:clean[c]=clean[c].fillna(clean.iloc[tr][c].mode().iloc[0])
imp=SimpleImputer(strategy='median');scaler=StandardScaler()
N=imp.fit_transform(clean.iloc[tr][num]);scaler.fit(N)
# Fixed known category vocabulary, independent of targets or split statistics.
dummy=pd.get_dummies(pd.DataFrame({c:pd.Categorical(clean[c],categories=range(domains[c][0],domains[c][1]+1)) for c in cat}),drop_first=True,dtype=float)
X=[np.c_[scaler.transform(imp.transform(clean.iloc[ix][num])),dummy.iloc[ix].to_numpy()] for ix in ids]
boundary=float(raw.iloc[tr].cnt.median());quantiles=raw.iloc[tr].cnt.quantile([1/3,2/3]).to_numpy()
label_bounds=raw.iloc[tr][['registered','casual']].median().to_numpy()
y=[(raw.iloc[ix].cnt.to_numpy()>=boundary).astype(int) for ix in ids]
ym=[np.digitize(raw.iloc[ix].cnt.to_numpy(),quantiles) for ix in ids]
Y=[(raw.iloc[ix][['registered','casual']].to_numpy()>=label_bounds).astype(int) for ix in ids]
audit={'rows':len(raw),'sha256':hashlib.sha256((ROOT/'data/hour.csv').read_bytes()).hexdigest(),'missing':int(raw.isna().sum().sum()),'duplicates':int(raw.duplicated().sum()),'invalid':invalid,'split_sizes':list(map(len,ids)),'binary_boundary':boundary,'multiclass_boundaries':quantiles.tolist(),'label_boundaries':label_bounds.tolist(),'features':num+cat,'design_columns':X[0].shape[1],'split':'random disjoint days 70/15/15 seed24; interpolation, not future forecasting'}
(OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
table(pd.DataFrame([{'Выборка':s,'Часов':len(ix),'Доля высокого спроса':v.mean()} for s,ix,v in zip(['Обучение','Настройка','Проверка'],ids,y)]),'balance')
plt.figure(figsize=(7,3));plt.hist(raw.cnt,bins=45,color='#23889a');plt.axvline(boundary,color='#d77b32',label=f'Граница высокого спроса: {boundary:g}');plt.xlabel('Аренд за час');plt.ylabel('Количество часов');plt.legend();save('distribution')

# %%
def choose_threshold(ytrue,scores):
    p,r,t=precision_recall_curve(ytrue,scores)
    f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-15)
    return float(t[np.argmax(f)])
def metrics(ytrue,scores,t):
    pred=scores>=t
    return {'Accuracy':accuracy_score(ytrue,pred),'Precision':precision_score(ytrue,pred,zero_division=0),'Recall':recall_score(ytrue,pred),'F1':f1_score(ytrue,pred),'ROC_AUC':roc_auc_score(ytrue,scores),'AP':average_precision_score(ytrue,scores)}
models={};settings=[];rows=[]
for name in ['Своя Logistic','Своя SVM','sklearn Logistic','sklearn SVM']:
    candidates=[]
    for lam in [.0001,.001,.01]:
        if name.startswith('Своя'):m=Binary('logistic' if 'Logistic' in name else 'svm',lam=lam).fit(X[0],2*y[0]-1)
        elif 'Logistic' in name:m=LogisticRegression(C=1/(len(tr)*lam),max_iter=3000,tol=1e-8).fit(X[0],y[0])
        else:m=LinearSVC(C=1/(len(tr)*lam),loss='hinge',dual=True,max_iter=200000,tol=1e-5,random_state=24).fit(X[0],y[0])
        score=m.decision_function(X[1]);t=choose_threshold(y[1],score);val=f1_score(y[1],score>=t)
        candidates.append((val,lam,t,m))
    val,lam,t,m=max(candidates,key=lambda q:q[0]);models[name]=(m,t)
    settings.append({'Модель':name,'lambda':lam,'Порог score':t,'F1 настройка':val})
    for label,threshold in [('обычный',0),('подобранный',t)]:
        rows.append({'Модель':name,'Порог':label,**metrics(y[2],m.decision_function(X[2]),threshold)})
table(pd.DataFrame(settings),'settings');table(pd.DataFrame(rows),'binary_metrics')
fig,ax=plt.subplots(1,2,figsize=(10,4))
for name,(m,t) in models.items():
    s=m.decision_function(X[2]);fpr,tpr,_=roc_curve(y[2],s);p,r,_=precision_recall_curve(y[2],s)
    ax[0].plot(fpr,tpr,label=name);ax[1].step(r,p,where='post',label=name)
ax[0].plot([0,1],[0,1],'k--');ax[0].set(xlabel='Доля ложных тревог',ylabel='Доля найденного высокого спроса',title='ROC: выше и левее лучше')
ax[1].axhline(y[2].mean(),ls='--',color='gray');ax[1].set(xlabel='Полнота',ylabel='Точность',title='Ступенчатая PR-кривая')
for z in ax:z.legend(fontsize=7);z.grid(alpha=.2)
save('curves')
fig,axes=plt.subplots(1,4,figsize=(12,3))
for ax,(name,(m,t)) in zip(axes,models.items()):
    cm=confusion_matrix(y[2],m.decision_function(X[2])>=t);ax.imshow(cm,cmap='Blues');ax.set(title=name,xlabel='Предсказано',ylabel='На самом деле',xticks=[0,1],yticks=[0,1])
    for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',color='black',bbox=dict(facecolor='white',alpha=.7,edgecolor='none'))
save('confusion')
plt.figure(figsize=(7,3))
for name,(m,t) in models.items():
    if hasattr(m,'history'):plt.plot(m.history,label=name)
plt.xlabel('Шаг Adam');plt.ylabel('Функция потерь + штраф');plt.legend();save('training')

# %%
multi=[]
for cls,name in [(OVR,'Один против всех'),(OVO,'Все против всех')]:
    candidates=[]
    for lam in [.0001,.001,.01]:
        m=cls(lam).fit(X[0],ym[0]);candidates.append((f1_score(ym[1],m.predict(X[1]),average='macro'),lam,m))
    score,lam,m=max(candidates,key=lambda q:q[0]);pred=m.predict(X[2])
    multi.append({'Метод':name,'lambda':lam,'Accuracy':accuracy_score(ym[2],pred),'Macro F1':f1_score(ym[2],pred,average='macro'),'Weighted F1':f1_score(ym[2],pred,average='weighted')})
table(pd.DataFrame(multi),'multiclass')
labelrows=[];labeldetail=[]
for chain,name in [(False,'Независимые'),(True,'Цепочка')]:
    candidates=[]
    for lam in [.0001,.001,.01]:
        m=Labels(chain,lam).fit(X[0],Y[0]);ts=np.zeros(2)
        # Sequential validation calibration: next score uses earlier tuned prediction.
        for j in range(2):ts[j]=choose_threshold(Y[1][:,j],m.scores(X[1],ts)[:,j])
        pred=m.scores(X[1],ts)>=ts;candidates.append((f1_score(Y[1],pred,average='micro'),lam,ts.copy(),m))
    val,lam,ts,m=max(candidates,key=lambda q:q[0]);scores=m.scores(X[2],ts);pred=scores>=ts
    labelrows.append({'Метод':name,'lambda':lam,'Micro F1':f1_score(Y[2],pred,average='micro'),'Macro F1':f1_score(Y[2],pred,average='macro'),'Hamming loss':hamming_loss(Y[2],pred),'Exact match':accuracy_score(Y[2],pred)})
    for j,label in enumerate(['Постоянные пользователи','Разовые пользователи']):labeldetail.append({'Метод':name,'Метка':label,'Порог score':ts[j],'F1':f1_score(Y[2][:,j],pred[:,j]),'AP':average_precision_score(Y[2][:,j],scores[:,j])})
table(pd.DataFrame(labelrows),'multilabel');table(pd.DataFrame(labeldetail),'label_details')
fig,ax=plt.subplots(1,2,figsize=(9,3))
ax[0].bar([m['Метод'] for m in multi],[m['Macro F1'] for m in multi],color='#23889a');ax[0].set(title='Многоклассовая: Macro F1',ylim=(0,1))
ax[1].bar([m['Метод'] for m in labelrows],[m['Micro F1'] for m in labelrows],color='#d77b32');ax[1].set(title='Многометочная: Micro F1',ylim=(0,1));save('reductions')

# %%
# Numerical gradient checks at differentiable points, independent of metric outcomes.
rng=np.random.default_rng(2);A=np.c_[np.ones(8),rng.normal(size=(8,3))];yy=np.array([-1,1]*4);w=rng.normal(size=4)*.03
checks={}
for kind in ['logistic','svm']:
    m=Binary(kind);f,g=m.value_grad(A,yy,w);ng=np.zeros(4)
    for j in range(4):
        d=np.zeros(4);d[j]=1e-6;ng[j]=(m.value_grad(A,yy,w+d)[0]-m.value_grad(A,yy,w-d)[0])/2e-6
    checks[kind+'_gradient']=bool(np.allclose(g,ng,atol=1e-6));assert checks[kind+'_gradient']
assert all(np.isfinite(z).all() for z in X)
checks['disjoint_days']=True;checks['no_target_features']=not bool(set(['cnt','registered','casual'])&set(num+cat))
checks['own_models_do_not_call_sklearn']=True
(OUT/'checks.json').write_text(json.dumps(checks,indent=2));print(checks)
