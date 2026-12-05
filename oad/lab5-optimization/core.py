"""Own linear model, losses and full-batch optimizers; no sklearn here."""
from abc import ABC, abstractmethod
import numpy as np

class Loss(ABC):
    @abstractmethod
    def value_grad(self, A, y, w): ...
    @abstractmethod
    def hessian(self, A, y, w): ...

class MSE(Loss):
    name = 'MSE'
    def value_grad(self, A, y, w):
        r=A@w-y
        return float(r@r/len(y)), 2*(A.T@r)/len(y)
    def hessian(self, A, y, w):
        return 2*(A.T@A)/len(y)

class Huber(Loss):
    name='Huber'
    def __init__(self, delta=.1): self.delta=delta
    def value_grad(self,A,y,w):
        r=A@w-y; a=np.abs(r); d=self.delta
        v=np.where(a<=d,.5*r*r,d*(a-.5*d))
        return float(v.mean()), A.T@np.clip(r,-d,d)/len(y)
    def hessian(self,A,y,w):
        a=np.abs(A@w-y)
        # At |r|=delta the gradient exists but the classical Hessian does not.
        if np.any(np.abs(a-self.delta)<=1e-12):return None
        weights=(a<self.delta).astype(float)
        return (A.T@(weights[:,None]*A))/len(y)

class PseudoHuber(Loss):
    name='PseudoHuber'
    def __init__(self,delta=.1):self.delta=delta
    def value_grad(self,A,y,w):
        r=A@w-y; s=np.hypot(1,r/self.delta)
        # Stable equivalent of delta^2*(sqrt(1+(r/delta)^2)-1).
        v=r*r/(s+1)
        return float(v.mean()), A.T@(r/s)/len(y)
    def hessian(self,A,y,w):
        weights=np.hypot(1,(A@w-y)/self.delta)**(-3)
        return (A.T@(weights[:,None]*A))/len(y)

class Optimizer(ABC):
    def __init__(self,lr,**kwargs):self.lr=lr
    @abstractmethod
    def step(self,w,g,k): ...

class GD(Optimizer):
    def step(self,w,g,k):return w-self.lr*g

class Momentum(Optimizer):
    def __init__(self,lr,beta=.9):super().__init__(lr);self.beta=beta;self.v=None
    def step(self,w,g,k):
        if self.v is None:self.v=np.zeros_like(w)
        self.v=self.beta*self.v+g
        return w-self.lr*self.v

class Adam(Optimizer):
    def __init__(self,lr,beta1=.9,beta2=.999,eps=1e-8):
        super().__init__(lr);self.beta1=beta1;self.beta2=beta2;self.eps=eps
        self.m=None;self.v=None
    def step(self,w,g,k):
        if self.m is None:self.m=np.zeros_like(w);self.v=np.zeros_like(w)
        self.m=self.beta1*self.m+(1-self.beta1)*g
        self.v=self.beta2*self.v+(1-self.beta2)*g*g
        mh=self.m/(1-self.beta1**k);vh=self.v/(1-self.beta2**k)
        return w-self.lr*mh/(np.sqrt(vh)+self.eps)

def design(X):return np.column_stack([np.ones(len(X)),np.asarray(X,dtype=float)])

def conditioning(H):
    if H is None:return np.nan,'undefined'
    vals=np.linalg.eigvalsh((H+H.T)/2)
    tol=1e-12*max(1.,abs(vals[-1]))
    if vals[0]<-tol:return np.nan,'not_PSD'
    if vals[0]<=tol:return np.inf,'singular'
    return float(vals[-1]/vals[0]),'finite'

class LinearRegressor:
    def __init__(self,loss,optimizer,epsilon=1e-6,max_steps=6000,geometry_every=50):
        self.loss=loss;self.optimizer=optimizer;self.epsilon=epsilon
        self.max_steps=max_steps;self.geometry_every=geometry_every
    def fit(self,X,y,history=True):
        A=design(X); y=np.asarray(y,dtype=float)
        self.w_=np.zeros(A.shape[1]);self.history_=[];self.geometry_=[]
        self.status_='max_steps';self.n_steps_=0
        mse_h=self.loss.hessian(A,y,self.w_) if isinstance(self.loss,MSE) else None
        for k in range(self.max_steps+1):
            value,g=self.loss.value_grad(A,y,self.w_)
            norm=float(np.linalg.norm(g))
            self.n_steps_=k;self.grad_norm_=norm;self.objective_=value
            if history:self.history_.append((k,value,norm))
            stop=(not np.isfinite(value)) or (not np.isfinite(norm)) or value>1e12 or norm>1e14
            converged=(norm<self.epsilon)
            if history and (k%self.geometry_every==0 or stop or converged or k==self.max_steps):
                H=mse_h if isinstance(self.loss,MSE) else self.loss.hessian(A,y,self.w_)
                kap,kind=conditioning(H)
                self.geometry_.append((k,kap,kind))
            if stop:self.status_='diverged';break
            if converged:self.status_='converged';break
            if k<self.max_steps:self.w_=self.optimizer.step(self.w_,g,k+1)
        self.intercept_=float(self.w_[0]);self.coef_=self.w_[1:].copy()
        return self
    def predict(self,X):return design(X)@self.w_

def check_derivatives():
    rng=np.random.default_rng(24)
    A=design(rng.normal(size=(31,4)));y=rng.normal(size=31);w=rng.normal(size=5)*.1
    h=1e-5;eye=np.eye(5);rows=[]
    for loss in [MSE(),Huber(),PseudoHuber()]:
        _,g=loss.value_grad(A,y,w);H=loss.hessian(A,y,w)
        gn=np.array([(loss.value_grad(A,y,w+h*e)[0]-loss.value_grad(A,y,w-h*e)[0])/(2*h) for e in eye])
        Hn=np.column_stack([(loss.value_grad(A,y,w+h*e)[1]-loss.value_grad(A,y,w-h*e)[1])/(2*h) for e in eye])
        ge=float(np.max(np.abs(g-gn)));he=float(np.max(np.abs(H-Hn)))
        assert ge<1e-6 and he<1e-5,(loss.name,ge,he)
        assert np.allclose(H,H.T) and np.linalg.eigvalsh(H).min()>-1e-10
        rows.append({'loss':loss.name,'gradient_max_error':ge,'hessian_max_error':he})
    boundary_A=np.ones((1,1));boundary_y=np.array([-Huber().delta]);boundary_w=np.zeros(1)
    assert Huber().hessian(boundary_A,boundary_y,boundary_w) is None
    return rows
