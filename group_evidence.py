"""Check whether reviews from the query and an item form separate clusters."""
import itertools
import numpy as np
from run_dense import setup
import torch
import torch.nn.functional as F
from review_consistency import metadata


def partition_weights(a,b,device):
    """All relabelings of the same observations, with original assignment first."""
    pairs = np.array(list(itertools.combinations(range(a+b),2)))
    rows = []
    for chosen in itertools.combinations(range(a+b),a):
        left = np.isin(pairs,chosen).sum(1)
        rows.append(np.choose(left,[2/(b*(b-1)), -2/(a*b), 2/(a*(a-1))]))
    return torch.tensor(pairs.T,device=device), torch.tensor(np.asarray(rows).T,device=device,dtype=torch.float32)


def gaps(k,weights):
    # Standardize the within-group minus cross-group contrast on this exact set.
    values = k @ weights
    sd,mu=torch.std_mean(values,dim=1,unbiased=False)
    return ((values[:,0]-mu)/sd.clamp(min=1.e-5)).clamp(-4,4)


class Evidence:
    def __init__(self, cache, data, train, test):
        names=["train_gold"]+(["test_queries"] if test else [])
        emb=np.concatenate([np.load(cache/(name+".npy")) for name in names])
        self.vec=torch.from_numpy(emb).cuda()
        self.vec=F.normalize(self.vec-self.vec[train].mean((0,1)),dim=2)
        self.meta=torch.tensor(np.concatenate([metadata(data,k) for k in names]),device="cuda",dtype=torch.float32)

    @torch.inference_mode()
    def score(self, ids, y, rows, library, left, right, n):
        lookup=np.full(n,-1,dtype=np.int32)
        lookup[y[library]]=library
        refs=lookup[ids]
        i,j=np.where(refs>=0)
        from_rows, to_rows=rows[i],refs[i,j]
        assert len(set(left)&set(right))==0 or not np.intersect1d(rows,library).size
        a,b=len(left),len(right)
        (l,r),w=partition_weights(a,b,self.vec.device)
        result=np.zeros((*ids.shape,6),dtype="f")
        for start in range(0,len(i),4096):
            sl=slice(start,start+4096)
            q=torch.as_tensor(from_rows[sl],device="cuda",dtype=torch.long)
            d=torch.as_tensor(to_rows[sl],device="cuda",dtype=torch.long)
            def pool(x):
                return torch.cat((x[q][:,left],x[d][:,right]),dim=1)
            v=pool(self.vec)
            sims=(v @ v.transpose(1,2))[:,l,r]
            aux=pool(self.meta)
            delta=(aux[:,l]-aux[:,r]).abs()
            scales=torch.tensor([180.,1.,.5,1.,1.],device="cuda")
            kernels=(-delta/scales).exp()
            columns=[gaps(sims,w)]+[gaps(kernels[:,:,col],w) for col in range(5)]
            result[i[sl],j[sl]]=torch.stack(columns,dim=1).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Invalid exchangeability measure")
        return result
