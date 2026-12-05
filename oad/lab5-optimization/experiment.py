from pathlib import Path
import sys, json, time, itertools, warnings, hashlib
ROOT=Path(__file__).resolve().parent
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LinearRegression,SGDRegressor
from sklearn.model_selection import train_test_split
import sklearn
from core import MSE,Huber,PseudoHuber,GD,Momentum,Adam,LinearRegressor,design,conditioning,check_derivatives

from bike_data import prepare_data, FEATURES
EPSILON=1e-6
SEARCH_STEPS=800
FINAL_STEPS=6000
LOSSES={'MSE':MSE,'Huber':Huber,'PseudoHuber':PseudoHuber}
OPTIMIZERS={'GD':GD,'Momentum':Momentum,'Adam':Adam}
def rmse(y,p):return float(np.sqrt(np.mean((np.asarray(y)-p)**2))*1000)

def param_grid(loss,A,name,version):
    # Global curvature upper bound: MSE is 2*A.T*A/n; both robust losses <= A.T*A/n.
    L=np.linalg.eigvalsh(A.T@A/len(A))[-1]*(2 if isinstance(loss,MSE) else 1)
    rates=[.2/L,.8/L,1.6/L]
    if name=='GD':return [{'lr':float(lr)} for lr in rates]
    if name=='Momentum':return [{'lr':float(lr),'beta':beta} for lr,beta in itertools.product(rates,[.5,.9])]
    rates=[1e-5,1e-4,1e-3] if version=='unscaled' else [.003,.03,.1]
    return [{'lr':lr,'beta1':b1,'beta2':b2} for lr,b1,b2 in itertools.product(rates,[.8,.9],[.99,.999])]

def run_experiments(progress=print):
    out=ROOT/'output';out.mkdir(exist_ok=True)
    data,y,meta,indices,X,scaled=prepare_data()
    derivative=pd.DataFrame(check_derivatives());derivative.to_csv(out/'derivative_checks.csv',index=False)
    pd.DataFrame({'row':np.concatenate(indices),'split':np.repeat(['train','val','test'],[len(x) for x in indices])}).to_csv(out/'split.csv',index=False)
    for name,frame in [('unscaled',X),('scaled',scaled)]:
        frame.assign(Rentals=1000*np.concatenate([y['train'],y['val'],y['test']])[np.argsort(np.concatenate(indices))]).to_csv(out/f'data_{name}.csv',index=False)
    models={};search=[];results=[];references=[];library_search=[]
    with threadpool_limits(limits=1):
        for version in ['unscaled','scaled']:
            Z=data[version];A=design(Z['train'])
            for lname,LossClass in LOSSES.items():
                loss=LossClass()
                # Independent numerical optimum to separate optimization error from model error.
                ref=minimize(lambda w:loss.value_grad(A,y['train'],w),np.zeros(A.shape[1]),
                    method='BFGS',jac=True,options={'gtol':1e-9,'maxiter':3000})
                ref_value,ref_grad=loss.value_grad(A,y['train'],ref.x)
                references.append({'version':version,'loss':lname,'objective':ref_value,
                    'full_gradient':float(np.linalg.norm(ref_grad)),'solver_success':bool(ref.success),
                    'solver_message':str(ref.message),'val_rmse_bikes':rmse(y['val'],design(Z['val'])@ref.x),
                    'test_rmse_bikes':rmse(y['test'],design(Z['test'])@ref.x)})
                for oname,Opt in OPTIMIZERS.items():
                    best=None;best_score=np.inf
                    for params in param_grid(loss,A,oname,version):
                        m=LinearRegressor(loss,Opt(**params),EPSILON,SEARCH_STEPS).fit(Z['train'],y['train'],history=False)
                        score=rmse(y['val'],m.predict(Z['val'])) if m.status_!='diverged' else np.inf
                        search.append({'version':version,'loss':lname,'optimizer':oname,**params,
                            'val_rmse_bikes':score,'status':m.status_,'steps':m.n_steps_,'gradient':m.grad_norm_})
                        if score<best_score:best_score=score;best=params
                    if best is None:raise RuntimeError(f'No stable candidate: {version,lname,oname}')
                    start=time.perf_counter()
                    m=LinearRegressor(loss,Opt(**best),EPSILON,FINAL_STEPS).fit(Z['train'],y['train'])
                    elapsed=time.perf_counter()-start
                    key=f'{version}_{lname}_{oname}';models[key]=m
                    pd.DataFrame(m.history_,columns=['step','objective','full_gradient']).to_csv(out/f'history_{key}.csv',index=False)
                    pd.DataFrame(m.geometry_,columns=['step','condition','kind']).to_csv(out/f'geometry_{key}.csv',index=False)
                    results.append({'version':version,'loss':lname,'optimizer':oname,'lr':best['lr'],
                        'params':json.dumps(best),'steps':m.n_steps_,'status':m.status_,
                        'gradient':m.grad_norm_,'objective':m.objective_,
                        'objective_gap':m.objective_-ref_value,'val_rmse_bikes':rmse(y['val'],m.predict(Z['val'])),
                        'test_rmse_bikes':rmse(y['test'],m.predict(Z['test'])),'seconds':elapsed})
                    progress(f'{key}: {m.status_}, k={m.n_steps_}, grad={m.grad_norm_:.3g}',flush=True)
            ols=LinearRegression().fit(Z['train'],y['train'])
            libraries=[('MSE','LinearRegression (OLS)',ols)]
            # Fixed-threshold Huber: SGDRegressor matches our empirical Huber loss without regularization.
            best_score=np.inf;best_lr=None
            for lr in ([1e-9,1e-8,1e-7] if version=='unscaled' else [1e-5,1e-4,1e-3,.01]):
                lib=SGDRegressor(loss='huber',epsilon=.1,penalty=None,alpha=0,learning_rate='constant',
                    eta0=lr,max_iter=500,tol=None,random_state=24).fit(Z['train'],y['train'])
                score=rmse(y['val'],lib.predict(Z['val']))
                library_search.append({'version':version,'loss':'Huber','eta0':lr,'val_rmse_bikes':score})
                if score<best_score:best_score=score;best_lr=lr
            lib=SGDRegressor(loss='huber',epsilon=.1,penalty=None,alpha=0,learning_rate='constant',
                eta0=best_lr,max_iter=2000,tol=None,random_state=24).fit(Z['train'],y['train'])
            libraries.append(('Huber',f'SGDRegressor Huber (eta0={best_lr:g})',lib))
            for lname,label,lib in libraries:
                w=np.r_[lib.intercept_,lib.coef_]
                v,g=LOSSES[lname]().value_grad(A,y['train'],w)
                results.append({'version':version,'loss':lname,'optimizer':label,'lr':best_lr if lname=='Huber' else np.nan,
                    'params':'penalty=None','steps':int(getattr(lib,'n_iter_',0)),
                    'status':'library_solver','gradient':float(np.linalg.norm(g)),'objective':v,
                    'objective_gap':np.nan,'val_rmse_bikes':rmse(y['val'],lib.predict(Z['val'])),
                    'test_rmse_bikes':rmse(y['test'],lib.predict(Z['test'])),'seconds':np.nan})
        # Same optimum under an invertible affine change of coordinates (OLS).
        o1=LinearRegression().fit(data['unscaled']['train'],y['train'])
        o2=LinearRegression().fit(data['scaled']['train'],y['train'])
        assert np.allclose(o1.predict(data['unscaled']['test']),o2.predict(data['scaled']['test']),atol=1e-8)
    frames={'results':pd.DataFrame(results),'search':pd.DataFrame(search),
            'references':pd.DataFrame(references),'library_search':pd.DataFrame(library_search)}
    for name,frame in frames.items():frame.to_csv(out/f'{name}.csv',index=False)
    meta.update({'search_steps':SEARCH_STEPS,'final_steps':FINAL_STEPS,'delta':.1,'geometry_every':50})
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'weights.json').write_text(json.dumps({k:m.w_.tolist() for k,m in models.items()},indent=2),encoding='utf-8')
    progress('Experiments complete.',flush=True)
    return frames,meta

if __name__=='__main__':run_experiments()
