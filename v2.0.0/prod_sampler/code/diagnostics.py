"""Input axes independent chain, retained time. No flattened walkers."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
def normal(x):
    return ndtri((rankdata(x,method='average')-.375)/(x.size+.25)).reshape(x.shape)
def varparts(x):
    w=x.var(1,ddof=1).mean()
    vp=w*(1-1/x.shape[1])+x.mean(1).var(ddof=1)
    return w,vp
def rhat(x):
    w,vp=varparts(x)
    return np.sqrt(vp/w) if w>0 else np.inf
def ess(x):
    # Biased autocovariance via zero-padded FFT. Initial positive monotone pairs.
    m,n=x.shape
    w,vp=varparts(x)
    if not (w>0 and vp>0): return 0.
    nf=1<<(2*n-1).bit_length()
    y=np.fft.rfft(x-x.mean(1,keepdims=True),nf,axis=1)
    ac=np.fft.irfft((y*y.conjugate()).real.mean(0),n=nf)[:n]/n
    rho=1-(w-ac)/vp
    rho[0]=1
    pairs=rho[:n//2*2].reshape(-1,2).sum(1)
    pairs=np.minimum.accumulate(pairs)
    tau=max(1.,2*pairs[pairs>0].sum()-1)
    return m*n/tau
def diag(x):
    m,n=x.shape
    split=np.concatenate((x[:,:n//2],x[:,-(n//2):]))
    norm=normal(split)
    rh=max(rhat(norm),rhat(normal(abs(split-np.median(split)))))
    bulk=ess(norm)
    tail=min(ess((split<=q).astype(float)) for q in np.quantile(split,[.05,.95]))
    means=x.mean(1)
    diff=np.ptp(means)
    sd=means.std(ddof=1)
    ok=np.isfinite([rh,bulk,tail,sd,diff]).all() and rh<1.01 and bulk>=400 and tail>=400 and diff<=.02
    return dict(mean=means.mean(),seed_range=diff,sd=sd,mcse_seed=sd/np.sqrt(m),rhat=rh,bulk=bulk,tail=tail,passed=int(ok and sd<=.01),core=int(ok))
