"""Independent binary classifiers and reductions; numpy only."""
import numpy as np

def sigmoid(z):
    z=np.clip(z,-40,40)
    return 1/(1+np.exp(-z))

class Binary:
    def __init__(self,kind='logistic',lam=.001,steps=700,lr=.03):
        self.kind,self.lam,self.steps,self.lr=kind,lam,steps,lr
    def value_grad(self,A,y,w):
        margin=y*(A@w); reg=w.copy();reg[0]=0
        if self.kind=='logistic':
            loss=np.logaddexp(0,-margin).mean()
            g=A.T@(-y*sigmoid(-margin))/len(y)
        else:
            loss=np.maximum(0,1-margin).mean()
            g=A.T@(-y*(margin<1))/len(y)
        return loss+self.lam/2*(reg@reg),g+self.lam*reg
    def fit(self,X,y):
        assert set(np.unique(y))=={-1,1}
        A=np.c_[np.ones(len(X)),X];w=np.zeros(A.shape[1]);m=w.copy();v=w.copy()
        self.history=[]
        for t in range(1,self.steps+1):
            f,g=self.value_grad(A,y,w);self.history.append(float(f))
            m=.9*m+.1*g;v=.999*v+.001*g*g
            w-=self.lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        self.w=w
        return self
    def decision_function(self,X):return self.w[0]+X@self.w[1:]
    def predict(self,X,threshold=0):return np.where(self.decision_function(X)>=threshold,1,-1)

class OVR:
    def __init__(self,lam=.001):self.lam=lam
    def fit(self,X,y):
        self.classes=np.unique(y)
        self.models=[Binary(lam=self.lam).fit(X,np.where(y==k,1,-1)) for k in self.classes]
        return self
    def predict(self,X):
        return self.classes[np.column_stack([m.decision_function(X) for m in self.models]).argmax(1)]

class OVO:
    def __init__(self,lam=.001):self.lam=lam
    def fit(self,X,y):
        from itertools import combinations
        self.classes=np.unique(y);self.models=[]
        for a,b in combinations(self.classes,2):
            ix=(y==a)|(y==b)
            self.models.append((a,b,Binary(lam=self.lam).fit(X[ix],np.where(y[ix]==b,1,-1))))
        return self
    def predict(self,X):
        votes=np.zeros((len(X),len(self.classes)))
        for a,b,m in self.models:
            positive=m.decision_function(X)>=0
            votes[:,np.where(self.classes==a)[0][0]]+=~positive
            votes[:,np.where(self.classes==b)[0][0]]+=positive
        # Deterministic tie break: first class in sorted order.
        return self.classes[votes.argmax(1)]

class Labels:
    def __init__(self,chain=False,lam=.001):self.chain,self.lam=chain,lam
    def fit(self,X,Y):
        self.models=[];Z=X.copy()
        for j in range(Y.shape[1]):
            self.models.append(Binary(lam=self.lam).fit(Z,2*Y[:,j]-1))
            if self.chain:Z=np.c_[Z,Y[:,j]]
        return self
    def scores(self,X,thresholds=None):
        Z=X.copy();out=[]
        thresholds=np.zeros(len(self.models)) if thresholds is None else thresholds
        for j,m in enumerate(self.models):
            s=m.decision_function(Z);out.append(s)
            if self.chain:Z=np.c_[Z,(s>=thresholds[j]).astype(int)]
        return np.column_stack(out)
