"""Refined-grid divergence on the worked example: unit G1, slab selections."""
import os as _os
_ROOT = _os.environ.get('PATHLEDGER_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, numpy as np
from scipy.special import gammaln
TH0=np.array([15.,25.,120.]); TH1=np.array([40.,80.,150.])
def shares(f,k,m):
    g=np.meshgrid(*[np.arange(m+1)]*k,indexing='ij'); c=np.stack([x.ravel() for x in g],1).astype(float); tot=c.sum(1)
    lp=gammaln(m+1)*k-gammaln(c+1).sum(1)-gammaln(m-c+1).sum(1)-(gammaln(k*m+1)-gammaln(tot+1)-gammaln(k*m-tot+1)); pi=np.exp(lp)
    fv=f(c/m); out=[]
    for i in range(k):
        a=np.where(tot>0,c[:,i]/np.maximum(tot,1),0.); b=np.where(tot<k*m,(m-c[:,i])/np.maximum(k*m-tot,1),0.)
        out.append(float((pi*(a-b)*fv).sum()))
    return out
def g1(xi, slabs, h):
    th=TH0+xi*(TH1-TH0); eta=2*th[:,0]-0.5*th[:,1]-25; d=th[:,2]
    fmin=np.where(eta<0,50.,0.); fmax=np.where(eta<0,50.,np.minimum(50.,d-100))
    inW=np.zeros(len(d),bool)
    for t in slabs: inW|=(xi[:,0]>=t)&(xi[:,1]<t+h)&(xi[:,0]<t+h+0.05)
    return np.where(inW&(eta>0),fmax,fmin)
res={}
for R,sl in {0:[],1:[0.5],2:[0.45,0.7],3:[0.42,0.62,0.82]}.items():
    for m in (30,60):
        res[f"R={R},m={m}"]=round(shares(lambda x: g1(x,sl,0.04),3,m)[0],2)
print(json.dumps(res)); json.dump(res,open(_os.path.join(_ROOT, 'results', 'refined_grid_divergence.json'),'w'))
