from pathlib import Path
import sys,json,itertools
R=Path(__file__).resolve().parent;FIVE=R.parent/'lab5-optimization'
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso,Ridge
from threadpoolctl import threadpool_limits
from bike_data import prepare_data
from core import MSE,Huber,PseudoHuber,Loss,Optimizer,design,conditioning,LinearRegressor
O=R/'output';O.mkdir(exist_ok=True)
EPS=1e-6

class RegularizedLoss(Loss):
    """Composes any lab-5 loss with L1 or L2, excluding the intercept."""
    def __init__(self,base,lam=0,kind='L2'):self.base=base;self.lam=lam;self.kind=kind
    def value_grad(self,A,y,w):
        q,g=self.base.value_grad(A,y,w);v=w.copy();v[0]=0
        if self.kind=='L2':return q+self.lam/2*(v@v),g+self.lam*v
        return q+self.lam*np.abs(v).sum(),g+self.lam*np.sign(v)
    def hessian(self,A,y,w):
        H=self.base.hessian(A,y,w)
        if H is None:return None
        if self.kind=='L1':return None if np.any(w[1:]==0) else H
        P=np.eye(len(w));P[0,0]=0
        return H+self.lam*P

class RMSProp(Optimizer):
    def __init__(self,lr,beta=.9,power=.5):super().__init__(lr);self.beta=beta;self.power=power;self.v=None
    def step(self,w,g,k):
        if self.v is None:self.v=np.zeros_like(w)
        self.v=self.beta*self.v+(1-self.beta)*g*g
        return w-self.lr/(1+k/100)**self.power*g/(np.sqrt(self.v)+1e-8)

def make_features(X):
    """Fixed, target-independent features. No fitting, selection or access to y."""
    B=X.copy();B['Rush']=X.WorkingDay*X.Hour.isin([7,8,9,16,17,18,19])
    B['HeatHumidity']=X.Temperature*X.Humidity/100
    B['HourSin']=np.sin(2*np.pi*X.Hour/24);B['HourCos']=np.cos(2*np.pi*X.Hour/24)
    for label,center in [('Morning',8),('Evening',17),('Night',0)]:
        distance=np.abs(X.Hour-center)
        distance=np.minimum(distance,24-distance)
        B[label+'Distance']=distance
        B[label+'Proximity']=np.exp(-.5*(distance/2)**2)
    return B

def expanded():
    data,y,meta,ids,X,z=prepare_data();tr,va,te=ids
    B=make_features(X)
    # The feature function only accepts X; row order, split and labels cannot fit it.
    assert np.allclose(B.sort_index(),make_features(X.iloc[::-1]).sort_index())
    assert not any('Curve' in c for c in B.columns)
    original=[c for c in B if not c.endswith('Proximity')]
    B[original].iloc[tr].assign(Target=y['train']).corr().to_csv(O/'correlation_before.csv')
    curves=[];params={}
    for label,center in [('Morning',8),('Evening',17),('Night',0)]:
        c=label+'Distance';name=label+'Proximity'
        params[c]={'center_hour':center,'width_hours':2,'formula':'exp(-0.5*(distance/2)**2)','target_used':False}
        for split,ix in zip(['train','val'],ids[:2]):
            curves.append({'feature':c,'split':split,'raw_r':np.corrcoef(B.iloc[ix][c],y[split])[0,1],
                'transformed_r':np.corrcoef(B.iloc[ix][name],y[split])[0,1]})
    pd.DataFrame(curves).to_csv(O/'linearization.csv',index=False)
    (O/'transforms.json').write_text(json.dumps(params,indent=2))
    mean=B.iloc[tr].mean();std=B.iloc[tr].std(ddof=0);Z=(B-mean)/std
    A={s:design(Z.iloc[ix]) for s,ix in zip(['train','val','test'],ids)}
    B.to_csv(O/'features_raw.csv',index=False);Z.to_csv(O/'features_scaled.csv',index=False)
    B.iloc[tr].assign(Target=y['train']).corr().to_csv(O/'correlation_after.csv')
    return A,y,['Intercept']+B.columns.tolist(),B,ids

def rmse(y,p):return float(np.sqrt(np.mean((y-p)**2))*1000)

def run():
    A,y,names,B,ids=expanded();T=A['train'];n=len(T);G=T.T@T/n;c=T.T@y['train']/n
    P=np.eye(len(c));P[0,0]=0;L=2*np.linalg.eigvalsh(G)[-1]
    rows=[];weights={};search=[]
    def add(label,w,lam,**kw):
        weights[label]=w.tolist();rows.append({'model':label,'lambda':lam,
            'val_rmse':rmse(y['val'],A['val']@w),'test_rmse':rmse(y['test'],A['test']@w),
            'zeros':int(np.sum(w[1:]==0)),'small':int(np.sum(np.abs(w[1:])<.001)),**kw})
    grid=[1e-5,1e-4,.001,.01,.1,1]
    best={k:(np.inf,None) for k in ['L1 GD','L1 GD threshold','Lasso']}
    for lam in grid:
        for factor in [.2,.8]:
            w=np.zeros(len(c))
            # Full-batch subgradient GD; sufficient statistics give the exact MSE gradient.
            for k in range(18000):
                v=w.copy();v[0]=0
                w-=factor/L/(1+k/1000)**.75*(2*(G@w-c)+lam*np.sign(v))
            for label,tol in [('L1 GD',0),('L1 GD threshold',.001),('L1 GD threshold',.005)]:
                w1=w.copy();w1[1:][np.abs(w1[1:])<tol]=0
                score=rmse(y['val'],A['val']@w1)
                search.append({'model':label,'lambda':lam,'factor':factor,'threshold':tol,'val_rmse':score})
                if score<best[label][0]:best[label]=(score,(w1.copy(),lam,factor,tol))
        lib=Lasso(alpha=lam/2,max_iter=100000,tol=1e-9).fit(T[:,1:],y['train'])
        w=np.r_[lib.intercept_,lib.coef_];score=rmse(y['val'],A['val']@w)
        search.append({'model':'Lasso','lambda':lam,'val_rmse':score})
        if score<best['Lasso'][0]:best['Lasso']=(score,(w,lam,None,0))
    for label,(_,params) in best.items():
        w,lam,factor,tol=params;add(label,w,lam,threshold=tol,factor=factor)
    ols=np.linalg.lstsq(T,y['train'],rcond=None)[0];add('OLS analytic',ols,0)
    best_r=(np.inf,None)
    for lam in grid:
        w=np.linalg.solve(G+lam/2*P,c);score=rmse(y['val'],A['val']@w)
        search.append({'model':'Ridge analytic','lambda':lam,'val_rmse':score})
        if score<best_r[0]:best_r=(score,(w,lam))
    w,lam=best_r[1];add('Ridge analytic',w,lam)
    # Separately select sklearn Ridge with exactly equivalent penalty normalization.
    candidates=[]
    for l in grid:
        lib=Ridge(alpha=n*l/2,solver='svd').fit(T[:,1:],y['train'])
        wl=np.r_[lib.intercept_,lib.coef_];score=rmse(y['val'],A['val']@wl)
        candidates.append((score,wl,l))
    _,wl,l=min(candidates,key=lambda x:x[0]);add('Ridge sklearn',wl,l,alpha=n*l/2)
    assert np.allclose(w,wl,atol=1e-7) and l==lam
    selected=np.abs(np.array(weights['Lasso']))>1e-8;selected[0]=True
    reduced=np.linalg.lstsq(T[:,selected],y['train'],rcond=None)[0]
    full=np.zeros(len(c));full[selected]=reduced;add('OLS after Lasso selection',full,0)
    keep=[names[j] for j in range(1,len(names)) if selected[j]]
    B.iloc[ids[0]][keep].corr().to_csv(O/'correlation_selected.csv')
    pd.DataFrame(weights,index=names).to_csv(O/'coefficients.csv')
    pd.DataFrame(rows).to_csv(O/'models.csv',index=False)
    pd.DataFrame(search).to_csv(O/'search_l1_ridge.csv',index=False)
    results=[];trials=[]
    for name,LossClass in [('MSE',MSE),('Huber',Huber),('PseudoHuber',PseudoHuber)]:
        for regularized in [False,True]:
            scorebest=np.inf;chosen=None
            for l,lr,beta,power in itertools.product(([.001,.01,.1] if regularized else [0]),[.003,.03],[.9,.99],[.5,1.]):
                loss=RegularizedLoss(LossClass(),l)
                m=LinearRegressor(loss,RMSProp(lr,beta,power),EPS,1000).fit(T[:,1:],y['train'],history=False)
                score=rmse(y['val'],m.predict(A['val'][:,1:]))
                trials.append({'loss':name,'lambda':l,'lr':lr,'beta':beta,'power':power,'val_rmse':score})
                if score<scorebest:scorebest=score;chosen=(l,lr,beta,power)
            l,lr,beta,power=chosen
            m=LinearRegressor(RegularizedLoss(LossClass(),l),RMSProp(lr,beta,power),EPS,8000).fit(T[:,1:],y['train'])
            key=name+('_L2' if regularized else '_none')
            pd.DataFrame(m.history_,columns=['step','objective','full_gradient']).to_csv(O/f'history_{key}.csv',index=False)
            pd.DataFrame(m.geometry_,columns=['step','condition','kind']).to_csv(O/f'geometry_{key}.csv',index=False)
            results.append({'loss':name,'regularized':regularized,'lambda':l,'lr':lr,'beta':beta,'power':power,
                'status':m.status_,'steps':m.n_steps_,'gradient':m.grad_norm_,
                'test_rmse':rmse(y['test'],m.predict(A['test'][:,1:]))})
            print(key,m.status_,m.n_steps_,flush=True)
    pd.DataFrame(results).to_csv(O/'optimization.csv',index=False)
    pd.DataFrame(trials).to_csv(O/'search_rmsprop.csv',index=False)
    # Finite-difference derivative checks of the reusable L2 wrapper.
    small=T[:40];yt=y['train'][:40];w=np.linspace(.01,.1,T.shape[1]);h=1e-5;eye=np.eye(len(w))
    for cls in [MSE,Huber,PseudoHuber]:
        loss=RegularizedLoss(cls(),.01);_,g=loss.value_grad(small,yt,w)
        gn=np.array([(loss.value_grad(small,yt,w+h*e)[0]-loss.value_grad(small,yt,w-h*e)[0])/(2*h) for e in eye])
        assert np.max(np.abs(g-gn))<1e-6
    assert np.max(np.abs(2*(G@ols-c)))<1e-7
    (O/'checks.json').write_text(json.dumps({'derivatives':True,'OLS_stationary':True,'Ridge_matches_sklearn':True,'features':names,'epsilon':EPS},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
