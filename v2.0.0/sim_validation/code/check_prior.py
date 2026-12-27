"""Independent CPU-only prior check against the approved moment-matching source."""
from engine import *
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from bayes_gpu_lognormal import make_prior_batch
uv=np.array([(i/50,j/25) for i,j in FULL])
prior=make_prior_batch(*uv.T,device='cpu',match='nominal')
errs={}
for key,attr in [('mc','mc'),('ms','ms'),('log_loc','lc'),('log_scale','lsd')]:
    ref=prior[key].numpy()
    observed=np.stack([np.broadcast_to(getattr(Model(np.array([1.]),u,v),attr),(3,)) for u,v in uv])
    errs[key]=float(np.abs(ref-observed).max())
check(max(errs.values())<1e-12,'prior mismatch')
meta=dict(differences=errs,points=len(uv),device='cpu',torch=torch.__version__,source=sha(R.parent/'code/bayes_gpu_lognormal.py'),model=sha(PROD/'model.py'))
atomic(R/'prior_check.json',encode(meta),True)
print(meta)
