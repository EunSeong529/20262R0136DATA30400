"""Learn two small residual projections over frozen review and product vectors."""
import numpy as np
from run_dense import setup
import torch
import torch.nn.functional as F
from torch import nn


class Projection(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q=nn.Linear(dim,dim,bias=False)
        self.d=nn.Linear(dim,dim,bias=False)
        nn.init.zeros_(self.q.weight)
        nn.init.zeros_(self.d.weight)

    def queries(self, q):
        return F.normalize(q+self.q(q),dim=-1)

    def docs(self, d):
        return F.normalize(d+self.d(d),dim=-1)


class Contrast:
    def __init__(self, cache, train, y, candidates, test=False):
        def read(key):
            return torch.from_numpy(np.load(cache/(key+".npy"))).cuda()
        self.train=torch.as_tensor(train,device="cuda",dtype=torch.long)
        self.y=torch.as_tensor(y[train],device="cuda",dtype=torch.long)
        assert len(candidates)==len(train) and len(np.unique(y[train]))==len(train)
        self.vec=read("train_gold")
        if test:
            self.vec=torch.cat((self.vec,read("test_queries")))
        self.center=self.vec[self.train].mean((0,1))
        self.products=read("catalog")
        self.titles=read("title_store")
        valid=candidates!=y[train,None]
        order=np.where(valid,np.arange(candidates.shape[1]),candidates.shape[1]).argsort(1)
        alt=np.take_along_axis(candidates,order[:,:48],1)
        assert not (alt==y[train,None]).any()
        self.alt=torch.as_tensor(alt,device="cuda",dtype=torch.long)

    def docs(self, mix):
        v=F.normalize(self.products+mix*self.titles)
        return F.normalize(v-v.mean(0))

    def queries(self,rows,pos):
        return F.normalize(self.vec[rows][:,pos].mean(1)-self.center)

    def fit(self, seed, mix, hard):
        torch.manual_seed(seed)
        model=Projection(self.vec.shape[-1]).cuda()
        avg=torch.optim.swa_utils.AveragedModel(model)
        optim=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.1)
        docs=self.docs(mix)
        tr=self.vec[self.train]-self.center
        for epoch in range(8):
            model.train()
            for batch in torch.randperm(len(tr),device="cuda").split(256):
                v=tr[batch]
                # Leave out up to two reviews per query, independently of the label.
                keep=torch.rand((len(v),5,1),device="cuda").argsort(1)<(3+epoch%3)
                q=model.queries(F.normalize((v*keep).sum(1)))
                p=model.docs(docs[self.y[batch]])
                score=30.*(q@p.T)
                target=torch.arange(len(v),device="cuda")
                loss=.5*(F.cross_entropy(score,target)+F.cross_entropy(score.T,target))
                if hard:
                    cols=torch.randint(48,(len(batch),8),device="cuda")
                    negatives=model.docs(docs[self.alt[batch].gather(1,cols)])
                    pos=(q*p).sum(1,keepdim=True)
                    neg=(q[:,None,:]*negatives).sum(2)
                    logits=torch.cat((pos,neg),1)*25.
                    loss=loss+.5*F.cross_entropy(logits,torch.zeros_like(target))
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optim.step()
            if epoch>=3:
                avg.update_parameters(model)
        print("Contrastive fit",seed,len(tr),"products",flush=True)
        return avg.module.eval()

    @torch.inference_mode()
    def signal(self,model,mix,rows,pos,ids):
        vec=self.queries(rows,pos)
        docs=self.docs(mix)
        q=model.queries(vec)
        d=model.docs(docs)
        # Use a retrieval density estimated without product assignments.
        bank=self.queries(self.train,pos)
        transformed=model.queries(bank)
        indexes=torch.as_tensor(ids,device="cuda",dtype=torch.long)
        def scores(left,right,sample):
            rev=torch.cat([(part@sample.T).topk(32,1).values.mean(1) for part in right.split(512)])
            pair=torch.cat([(right[ix]*a[:,None]).sum(2) for ix,a in zip(indexes.split(128),left.split(128))])
            return pair, pair-.65*rev[indexes]
        raw,base=scores(vec,docs,bank)
        learned,adj=scores(q,d,transformed)
        return torch.stack([raw,base,learned,adj],2).cpu().numpy()


def train_views(engine):
    for seed,mix,hard in ((42,.5,False),(43,1.5,True)):
        yield engine.fit(seed,mix,hard),mix


WEIGHT = 10.
BOUND = 1.5


def ensemble_scores(baseline, views):
    """Blend only the *change* in density-adjusted similarity after training."""
    if len(views) != 2 or any(t.shape != (*baseline.shape,4) or
                              not np.isfinite(t).all() for t in views):
        raise ValueError("Invalid contrastive predictions")
    if np.isnan(baseline).any() or np.isposinf(baseline).any():
        raise ValueError("Invalid baseline")
    scores = np.mean(views,axis=0)
    delta = scores[:,:,3] - scores[:,:,1]
    # The first 128 are distinct. Additional matches can include duplicates.
    center = np.median(delta[:,:128],axis=1,keepdims=True)
    return baseline + np.clip(WEIGHT * (delta-center), -BOUND, BOUND)
