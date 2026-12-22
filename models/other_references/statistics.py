"""Statistical fits take only training arrays. Forecast methods never see later observations."""
import numpy as np
import torch
from . import LEADS

def training_end(o):
    end=int((o.years<=2015).sum())
    assert o.years[end-1]==2015 and o.years[end]==2016 and end==o.splits["train"][-1]+31
    return end

def seasonal_indices(years,doy,members=24):
    # One coherent trajectory per historical year. Leap-day uses Feb 28 in non-leap years.
    starts=[]
    for year in np.unique(years):
        row=np.full(366,-1,dtype=np.int64)
        ix=np.flatnonzero(years==year)
        row[doy[ix]]=ix
        if row[365]<0:row[365]=row[58]
        if (row<0).any():raise ValueError("incomplete historical year")
        starts.append(row)
    starts=np.asarray(starts)
    # Exclude the last year in all seasons so even Dec 31 has 30 observed future days.
    if members>len(starts)-1:raise ValueError("not enough historical trajectories")
    take=np.linspace(0,len(starts)-2,members).round().astype(int)
    out=starts[take].T.copy()
    assert out.max()+30<len(years) and len(np.unique(take))==members
    return out

def trend_fit(train):
    # Linear least squares on seasonally adjusted daily observations, dates in days.
    n=len(train)
    t=torch.arange(n,device=train.device,dtype=train.dtype)-(n-1)/2
    mean=train.mean(0)
    slope=(t@train.flatten(1)/t.square().sum()).reshape_as(mean)
    return mean,slope,(n-1)/2

def damped_fit(train):
    # Empirical local autocorrelation at each forecast lag. Zero-variance cells revert to zero.
    flat=train.flatten(1)
    energy=sum(v.square().sum(0) for v in flat.split(240))
    out=[]
    for k in LEADS:
        a=energy-flat[-k:].square().sum(0)
        b=energy-flat[:k].square().sum(0)
        # Chunked products avoid allocating a second multi-GB training array.
        cross=torch.zeros_like(energy)
        for i in range(0,len(train)-k,240):
            j=min(i+240,len(train)-k)
            cross.add_((flat[i:j]*flat[i+k:j+k]).sum(0))
        rho=cross/(a*b).clamp_min(1e-16).sqrt()
        out.append(rho.clamp(0,1).reshape_as(train[0]))
    return torch.stack(out)

def eof_lim(train,area,rank=64):
    # Discrete one-day LIM in the leading EOF subspace. Fit on train dates only.
    # Randomized range finder on area-weighted covariance, streaming by date.
    flat=train.flatten(1)
    mu=flat.mean(0)
    scale=area.flatten().sqrt()
    dim=min(rank+12,len(mu),len(train)-1)
    rank=min(rank,dim)
    gen=torch.Generator(device=train.device).manual_seed(41)
    q=torch.randn(len(mu),dim,device=train.device,generator=gen,dtype=train.dtype)
    for _ in range(2):
        covq=torch.zeros_like(q)
        for block in flat.split(256):
            x=(block-mu)*scale
            covq.addmm_(x.T,x@q)
        q=torch.linalg.qr(covq,mode="reduced").Q
    coeff=torch.cat([((v-mu)*scale)@q for v in flat.split(256)])
    rotation=torch.linalg.svd(coeff,full_matrices=False).Vh[:rank].T
    basis=q@rotation
    z=(coeff@rotation).double()
    a,b=z[:-1],z[1:]
    gram=a.T@a
    ridge=1e-6*gram.diag().mean().clamp_min(1e-12)
    step=torch.linalg.solve(gram+ridge*torch.eye(rank,device=train.device,dtype=z.dtype),a.T@b)
    # Enforce a non-expanding spectral radius for the finite-sample transition.
    step=step/torch.linalg.eigvals(step).abs().max().clamp_min(1.)
    ops=torch.stack([torch.linalg.matrix_power(step,k) for k in LEADS]).to(train.dtype)
    return mu,scale[:,None]*basis,ops,(basis/scale.clamp_min(1e-9)[:,None]).T

@torch.no_grad()
def fit(name,o):
    end=training_end(o)
    train=o.sst[:end]
    leads=o.leads
    if name=="trend":
        offset,rate,center=trend_fit(train)
        def predict(j):
            dates=(j[:,None]+leads-center).to(train.dtype)
            return (offset+dates[...,None,None]*rate)[:,None]
    elif name=="damped":
        rho=damped_fit(train)
        def predict(j):return (o.sst[j,None]*rho)[:,None]
    elif name=="clim24":
        starts=seasonal_indices(o.years[:end],o.doy[:end].cpu().numpy())
        calendar=torch.as_tensor(starts,device=train.device)
        def predict(j):return train[calendar[o.doy[j]][:,:,None]+leads]
    elif name=="lim":
        mu,encode,ops,decode=eof_lim(train,o.w)
        def predict(j):
            coeff=(o.sst[j].flatten(1)-mu)@encode
            return ((coeff[:,None,None,:]@ops).squeeze(-2)@decode+mu).reshape(len(j),1,len(LEADS),*o.mask.shape)
    else:raise ValueError(name)
    return predict
