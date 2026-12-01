"""Exchangeable local RNA states with partial set supervision.

Functional names supervise source-local states; there is no50-class output
head. Inference exports measured gene witnesses to an open-vocabulary decoder.
Attention is a selection mechanism, not a causal explanation.
"""
from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

@dataclass
class Config:
    genes:int
    dim:int=96
    states:int=8
    heads:int=4
    layers:int=1

class Block(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.qnorm=nn.LayerNorm(d);self.knorm=nn.LayerNorm(d)
        self.cross=nn.MultiheadAttention(d,h,batch_first=True,dropout=0)
        self.snorm=nn.LayerNorm(d);self.selfattn=nn.MultiheadAttention(d,h,batch_first=True,dropout=0)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.GELU(),nn.Linear(d*2,d))
    def forward(self,s,g,mask):
        kv=self.knorm(g);u,w=self.cross(self.qnorm(s),kv,kv,key_padding_mask=~mask,need_weights=True,average_attn_weights=True)
        s=s+u;q=self.snorm(s);s=s+self.selfattn(q,q,q,need_weights=False)[0]
        return s+self.ff(s),w

class StateModel(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;d=config.dim
        self.genes=nn.Embedding(config.genes,d)
        nn.init.normal_(self.genes.weight,std=.1)
        self.values=nn.Sequential(nn.Linear(3,d),nn.GELU(),nn.Linear(d,d))
        self.queries=nn.Parameter(torch.randn(config.states,d)*.1)
        self.blocks=nn.ModuleList([Block(d,config.heads) for _ in range(config.layers)])
        self.norm=nn.LayerNorm(d);self.recon_q=nn.Linear(d,d,bias=False);self.recon_k=nn.Linear(d,d,bias=False)
        self.readout=nn.Sequential(nn.Linear(d*2,d),nn.GELU(),nn.Linear(d,1))
    def forward(self,ids,values,measured):
        if values.shape!=(*measured.shape,3) or measured.dtype!=torch.bool:raise ValueError('invalid input layout')
        if not measured.any(1).all():raise ValueError('no measuredRNA')
        static=self.genes(ids);g=static[None]+self.values(values.masked_fill(~measured[:,:,None],0))
        s=self.queries[None].expand(len(values),-1,-1)
        for block in self.blocks:s,w=block(s,g,measured)
        s=self.norm(s)
        # A gene decoder sees static identity and state tokens, never its value.
        weights=torch.softmax(self.recon_q(static)[None]@self.recon_k(s).transpose(1,2)/(self.config.dim**.5),dim=-1)
        reconstruction=self.readout(torch.cat([weights@s,static[None].expand(len(s),-1,-1)],dim=-1)).squeeze(-1)
        return {'states':s,'reconstruction':reconstruction,'attention':w}

def features(rank,mean,std):
    z=((rank-mean)/std.clamp(min=.02)).clamp(-6,6)
    return torch.stack([rank,z,(rank<=0).to(rank.dtype)],dim=-1)

def partial_set_loss(states,clause_ids,vectors):
    """Only observed clauses are assigned; an unmentioned state has no label."""
    s=F.normalize(states,dim=-1);terms=[];assignments=[]
    for i,labels in enumerate(clause_ids):
        labels=[int(x) for x in labels if x>=0]
        if not labels:continue
        target=vectors[labels];cost=1-target@s[i].T
        rows,cols=linear_sum_assignment(cost.detach().cpu().numpy())
        terms.append(cost[rows,cols].mean());assignments.append((i,rows.tolist(),cols.tolist()))
    # Preserve the same graph when this batch contains no observed fragments.
    return (torch.stack(terms).mean() if terms else states.sum()*0),assignments

def objective(result,target,visible,clause_ids,vectors,language_weight):
    error=(result['reconstruction']-target)**2
    reconstruction=error[~visible].mean()+.1*error[visible].mean()
    s=F.normalize(result['states'],dim=-1);gram=s@s.transpose(1,2)
    off=~torch.eye(s.shape[1],dtype=torch.bool,device=s.device)
    diversity=(gram[:,off]**2).mean();language,_=partial_set_loss(result['states'],clause_ids,vectors)
    return reconstruction+.02*diversity+language_weight*language,{'RNA_loss':reconstruction,'language_loss':language,'diversity_loss':diversity}

def export_config(model):return asdict(model.config)
