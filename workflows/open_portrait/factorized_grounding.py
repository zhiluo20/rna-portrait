"""Prospective decomposition of witness loss and witness-guided assignment.

The reference module is a byte-identical frozen V3 copy. Disabled factors are
not inspected. No class head, no inference program IDs, no forced active slots.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from v3_reference import StateModel as V3StateModel, Config, features

class GroundedStateModel(V3StateModel):
    def allocation_logits(self, static, states):
        query=self.recon_q(static)
        if static.ndim==2:
            query=query[None]
        elif static.ndim!=3:
            raise ValueError("Static gene embeddings must be [G,D] or [B,G,D]")
        return query @ self.recon_k(states).transpose(1,2) / (self.config.dim**.5)

    def witness_logits(self, gene_ids, states):
        return self.allocation_logits(self.genes(gene_ids), states)

    def forward(self, ids, values, measured):
        if values.shape!=(*measured.shape,3) or measured.dtype!=torch.bool:
            raise ValueError("Invalid V3 input layout")
        if not measured.any(1).all():
            raise ValueError("No measured RNA")
        static=self.genes(ids)
        g=static[None]+self.values(values.masked_fill(~measured[:,:,None],0))
        s=self.queries[None].expand(len(values),-1,-1)
        for block in self.blocks:
            s,w=block(s,g,measured)
        s=self.norm(s)
        logits=self.allocation_logits(static,s)
        weights=torch.softmax(logits,dim=-1)
        reconstruction=self.readout(torch.cat([
            weights@s,static[None].expand(len(s),-1,-1)],dim=-1)).squeeze(-1)
        return {"states":s,"reconstruction":reconstruction,"attention":w,
                "affinity_logits":logits,"affinity":weights}

def positive_edge_cost(logits, bounds, incidence_weights):
    """Return [B,F,K] decomposable costs.

    incidence_weights[b,f,g] = 1/(m_g*N_eligible) for eligible positive edges.
    Bounds and zero incidence for padding are prepared before training.
    """
    log_affinity=F.log_softmax(logits,dim=-1)
    h=F.relu(bounds.log().unsqueeze(-1)-log_affinity).square()
    return torch.bmm(incidence_weights,h)

def auxiliary_loss(model, states, clause_ids, vectors=None, witness=None,
                   alignment=False, witness_enabled=False, witness_matching=None):
    zero=states.sum()*0
    if witness_matching is None:
        witness_matching = witness_enabled
    if not alignment and bool(witness_enabled) != bool(witness_matching):
        raise ValueError("Independent witness factors require alignment; no base matching cost is defined without it")
    if not alignment and not witness_enabled and not witness_matching:
        return zero,zero,{"assignment_count":0,"observed_profiles":0}
    labels=torch.as_tensor(clause_ids,dtype=torch.long,device=states.device)
    if labels.ndim!=2 or labels.shape[0]!=len(states):
        raise ValueError("Clause layout must be [B,F]")
    observed=labels>=0
    counts=observed.sum(-1)
    if alignment and torch.any(counts>states.shape[1]):
        raise ValueError("More matching fragments than available latent slots")
    if not torch.any(counts):
        return zero,zero,{"assignment_count":0,"observed_profiles":0}
    n_profiles=int((counts>0).sum().item())
    B,FN=labels.shape
    K=states.shape[1]
    text_cost=None
    witness_cost=None
    combined=torch.zeros((B,FN,K),dtype=states.dtype,device=states.device)
    if alignment:
        if vectors is None:
            raise ValueError("Enabled alignment requires frozen source vectors")
        # Frozen source vectors already have unit norm, as in exact V3.
        target=vectors[labels.clamp_min(0)]
        text_cost=1-torch.bmm(target,F.normalize(states,dim=-1).transpose(1,2))
        combined=combined+0.5*text_cost/counts.clamp_min(1)[:,None,None]
    if witness_enabled or witness_matching:
        if witness is None:
            raise ValueError("Enabled witness package requires precomputed edges")
        witness_cost=positive_edge_cost(
            model.witness_logits(witness["gene_ids"],states),
            witness["bounds"],witness["incidence_weights"])
        if witness_cost.shape!=combined.shape:
            raise ValueError("Witness fragment layout differs from source incidence")
        if witness_matching:
            combined=combined+0.1*witness_cost
        witness_rows=witness["incidence_weights"].sum(-1)>0
    # Alignment has all observed rows. Witness-only has no arbitrary empty row.
    rows=observed if alignment else observed & witness_rows
    detached=combined.detach().cpu().numpy()
    row_mask=rows.detach().cpu().numpy()
    chosen=[]
    for b in range(B):
        ids=np.flatnonzero(row_mask[b])
        if not len(ids):
            continue
        if len(ids)>K:
            raise ValueError("Too many injective matching rows")
        rr,cc=linear_sum_assignment(detached[b,ids])
        chosen.extend((b,int(ids[r]),int(c)) for r,c in zip(rr,cc))
    text=zero
    weak=zero
    if chosen:
        b,f,k=map(list,zip(*chosen))
        if alignment:
            text=(text_cost[b,f,k]/counts[b]).sum()/n_profiles
        if witness_enabled:
            weak=witness_cost[b,f,k].sum()/n_profiles
    return text,weak,{"assignment_count":len(chosen),"observed_profiles":n_profiles}

def objective(model,result,target,visible,clause_ids=None,vectors=None,witness=None,
              alignment=False,witness_enabled=False,witness_matching=None):
    error=(result["reconstruction"]-target)**2
    reconstruction=error[~visible].mean()+0.1*error[visible].mean()
    s=F.normalize(result["states"],dim=-1)
    gram=s@s.transpose(1,2)
    off=~torch.eye(s.shape[1],dtype=torch.bool,device=s.device)
    diversity=(gram[:,off]**2).mean()
    text,weak,qa=auxiliary_loss(model,result["states"],clause_ids,vectors,witness,
                               alignment,witness_enabled,witness_matching)
    total=reconstruction+0.02*diversity
    if alignment:
        total=total+0.5*text
    if witness_enabled:
        total=total+0.1*weak
    return total,{"RNA_loss":reconstruction,"diversity_loss":diversity,
                  "alignment_loss":text,"witness_loss":weak},qa
