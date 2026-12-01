import math
import torch
from torch.nn import functional as F
PROPOSAL_TEMPERATURE=.2
NORMALIZE_EPS=1e-12
def query_responses(states, queries):
    """Permutation-invariant smooth-max cosine response [B,P], with no head.

    phi=tau*log(mean_k(exp(cos(s_bk,q_p)/tau))). For nonzero vectors,
    phi is between -1 and 1, and max(cos)-tau*log(K) <= phi <= max(cos).
    This is a query response, not a decoded state name or an inference output.
    """
    s=F.normalize(states,dim=-1,eps=NORMALIZE_EPS)
    q=F.normalize(queries,dim=-1,eps=NORMALIZE_EPS)
    cosine=torch.einsum('bkd,pd->bpk',s,q)
    return PROPOSAL_TEMPERATURE*(torch.logsumexp(cosine/PROPOSAL_TEMPERATURE,dim=-1)-math.log(states.shape[1]))
