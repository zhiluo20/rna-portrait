"""Original paired objectives. The run wrapper owns device/resource selection."""
from design import CELLS

def base_loss(model,b,cell):
 import factorized_grounding as F
 _,kind,direct,matching=next(c for c in CELLS if c[0]==cell)
 result=model(b["ids"],b["features"],b["visible"])
 l,parts,qa=F.objective(model,result,b["features"][:,:,1],b["visible"],b["clauses"],b["vectors"],b["witness"],kind!="none",direct,matching)
 return result,l,parts,qa

def intervention(model,b,c,torch):
 from torch.utils.checkpoint import checkpoint
 from query_response_reference import query_responses
 original=model(b["ids"],b["features"],b["visible"])["states"]
 if original.dtype!=torch.float32 or not torch.isfinite(original).all():raise ValueError("finite FP32 original states")
 zero=original.sum()*0
 if len(c["delta"])==0:return zero,c["QA"]
 chunks=[]
 def one(features,mask):
  s=model(b["ids"],features,mask)["states"]
  if s.dtype!=torch.float32 or not torch.isfinite(s).all():raise ValueError("finite FP32 CF states")
  return s
 for start in range(0,len(c["delta"]),4):
  fv,vm=c["features"][start:start+4],c["visible"][start:start+4]
  chunks.append(checkpoint(one,fv,vm,use_reentrant=False,preserve_rng_state=True)if torch.is_grad_enabled()else one(fv,vm))
 states=torch.cat(chunks)
 phi=query_responses(original,c["queries"]);cf=query_responses(states,c["queries"])
 residual=phi[c["recipient_positions"],c["program_indices"]]-cf[torch.arange(len(states),device=states.device),c["program_indices"]]-c["delta"]
 terms=[residual[torch.tensor(g,dtype=torch.long,device=states.device)].square().mean()for g in c["pair_groups"]]
 return torch.stack(terms).mean(),c["QA"]

def objective(model,b,cell,*,enabled,binding,torch):
 result,l,parts,qa=base_loss(model,b,cell)
 if not enabled:return result,l,parts,qa
 c,cqa=intervention(model,b,binding,torch)
 return result,l+.1*c,dict(parts,intervention_RNA_proxy_loss=c),dict(qa,intervention=cqa)
