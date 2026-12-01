"""Load digest-checked prepared source arrays and construct the historical per-step packet."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import factorized_grounding as F
from design import CELLS, step_recipe


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(array):
    header = json.dumps([str(array.dtype), list(array.shape)]).encode() + b"\0"
    h = hashlib.sha256(header)
    h.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return h.hexdigest()


def binding(directory, active_seed):
    root = Path(directory)
    manifest = json.loads((root / "MANIFEST.json").read_bytes())

    pins = json.loads(Path(__file__).with_name("prepared-inputs.json").read_bytes())
    if any(manifest.get(name) != spec for name, spec in pins.items()):
        raise ValueError("Prepared bundle differs from the pinned training release")

    def checked(name):
        path = root / name
        spec = manifest[name]
        if path.stat().st_size != spec["size"] or sha(path) != spec["sha256"]:
            raise ValueError("Prepared source fingerprint changed: " + name)
        return path

    def arrays(name, keys):
        with np.load(checked(name), allow_pickle=False) as f:
            return {k: f[k] for k in keys}

    meta = SimpleNamespace(**json.loads(checked("metadata.json").read_bytes()))
    full = np.load(checked("ranks_full.npy"), mmap_mode="r", allow_pickle=False)
    inp = arrays("model_inputs.npz", ("rank", "mean", "std", "symbols", "full_indices"))
    rank, mean, std = (inp[k] for k in ("rank", "mean", "std"))
    cert_path = checked("provenance/dataset_certificate.json")
    cert = json.loads(cert_path.read_bytes())
    certsha = hashlib.sha256(json.dumps(cert, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if certsha != "42a602820e33094380f97dfc637b04788d17be75d518d0a1d25429eef66caf69":
        raise ValueError("Historical logical dataset certificate changed")
    for k in ("rank", "mean", "std"):
        if array_hash(inp[k]) != cert[k + "_sha256"]:
            raise ValueError(k + " tensor changed")
    if list(inp["symbols"].astype(str)) != meta.encoder_symbols or rank.shape != (19066, 8192) or full.shape != (19066, 17522):
        raise ValueError("Historical feature axes changed")
    sup = arrays("SOURCE_SUPERVISION.npz", ("clause_ids", "gene_ids", "bounds", "incidence_weights"))
    v = arrays("language_vectors.npz", ("programs", "language", "opaque"))
    seed_name = "seed" + str(active_seed)
    draws = {active_seed: arrays("INPUT_DRAWS_" + seed_name + ".npz", ("batches", "original_gene_ids", "original_visible", "full_visible"))}
    plan = arrays(seed_name + "/MATCHED_PLAN.npz", ("batches",))
    if not np.array_equal(plan["batches"], draws[active_seed]["batches"]):
        raise ValueError("Paired batch plan differs")
    q = arrays(seed_name + "/queries.npz", ("queries", "program_ids"))
    if list(q["program_ids"].astype(str)) != meta.program_ids or list(v["programs"].astype(str)) != meta.program_ids:
        raise ValueError("Program order differs")
    queries = {active_seed: SimpleNamespace(queries=q["queries"])}
    initial = torch.load(checked(seed_name + "/INITIAL_STATE.pt"), map_location="cpu", weights_only=True)
    donors = dict(meta.donors)
    P = len(meta.program_ids)
    train_rows = np.array([i for i, ident in enumerate(meta.identities) if ident["role"] == "source_train"])
    if len(train_rows) != 9377:
        raise ValueError("Source training role changed")
    observed = np.zeros((len(meta.identities), P), dtype=bool)
    lookup = {gene: i for i, gene in enumerate(meta.full_symbols)}
    for j, members in enumerate(meta.mapped):
        ids = [lookup[gene] for gene in members]
        if ids:
            observed[train_rows, j] = np.isfinite(full[np.ix_(train_rows, ids)].astype(np.float16)).all(axis=1)
    if array_hash(observed) != cert["source_train_proxy_observed_sha256"]:
        raise ValueError("Historical observation mask differs")
    for a in (full, rank, mean, std, *draws[active_seed].values()):
        a.flags.writeable = False


    def base(seed,step,cell):
     rec=step_recipe(seed,step);draw=draws[seed];rows=draw["batches"][step].copy()
     ids=np.arange(8192,dtype=np.int64)if rec["view_genes"]==8192 else draw["original_gene_ids"][step].copy()
     mask=draw[rec["mask"]][rec["mask_index"]].copy()
     if any(meta.identities[int(i)]["role"]!="source_train"for i in rows)or any(a.flags.writeable for a in (full,rank,mean,std,*draw.values())):raise ValueError("owned immutable per-step train binding")
     if len(ids)!=rec["view_genes"]or mask.shape!=(16,len(ids))or len(set(map(int,ids)))!=len(ids)or not mask.any(-1).all()or not(~mask).any(-1).all():raise ValueError("original per-step view/mask")
     ranks=torch.from_numpy(rank[rows[:,None],ids[None,:]].astype(np.float32));f=F.features(ranks,torch.from_numpy(mean[ids].copy()),torch.from_numpy(std[ids].copy()))
     _,kind,direct,matching=next(c for c in CELLS if c[0]==cell)
     w={k:torch.from_numpy(sup[k][rows].copy())for k in("gene_ids","bounds","incidence_weights")}if direct or matching else None
     vec=None if kind=="none"else torch.from_numpy(v["language"if kind=="text"else"opaque"].copy())
     return rows,ids,mask,{"ids":torch.from_numpy(ids),"features":f,"visible":torch.from_numpy(mask),"clauses":torch.from_numpy(sup["clause_ids"][rows].copy()),"vectors":vec,"witness":w}

    def bind(seed,step,cell,need_cint,audit=False):
     rows,ids,mask,b=base(seed,step,cell);c=None;raw=None
     if need_cint:
      unique=list(dict.fromkeys(map(int,rows)))
      for i in rows:
       donor=donors[int(i)]
       if donor is not None and donor not in unique:unique.append(donor)
      local={g:i for i,g in enumerate(unique)};localbase=torch.tensor([local[int(i)]for i in rows],dtype=torch.int64)
      ranks=torch.from_numpy(rank[np.array(unique)[:,None],ids[None,:]].astype(np.float32));seen=set();triples=[];keys=[]
      for pos,i0 in enumerate(rows):
       i=int(i0);donor=donors[i]
       if donor is None:continue
       if meta.identities[i]["study"]!=meta.identities[donor]["study"]or meta.identities[i]["participant_group"]==meta.identities[donor]["participant_group"]or meta.identities[donor]["role"]!="source_train":raise ValueError("per-step donor binding")
       for j in range(P):
        key=(min(i,donor),max(i,donor),j)
        if key in seen:continue
        seen.add(key);triples.append((pos,local[donor],j));keys.append((min(i,donor),max(i,donor)))
      rs=torch.tensor(triples,dtype=torch.int64).reshape(-1,3)
      gene_names=tuple(meta.encoder_symbols[int(k)]for k in ids)
      pm=torch.tensor([[g in set(m)for g in gene_names]for m in meta.mapped],dtype=torch.bool)
      counts=torch.tensor([len(m)for m in meta.mapped],dtype=torch.int64);measured=torch.ones_like(ranks,dtype=torch.bool)
      # The original per-storage order is retained, including raw proxy bytes.
      quantlocal=full[np.asarray(unique)].astype(np.float16).astype(np.float32);lp=[];lo=[]
      for members in meta.mapped:
       mi=[meta.full_symbols.index(g)for g in members]
       if mi:
        qv=quantlocal[:,mi];valid=np.isfinite(qv).all(-1);lp.append(np.where(valid,qv.mean(-1),np.nan));lo.append(valid)
       else:lp.append(np.full(len(unique),np.nan,dtype=np.float32));lo.append(np.zeros(len(unique),bool))
      pvalues=torch.from_numpy(np.stack(lp,1));pobs=torch.from_numpy(np.stack(lo,1))
      if not np.array_equal(pobs.numpy(),observed[np.asarray(unique)]):raise ValueError("per-storage proxy observation differs from owned cache")
      if len(rs):
       pos,di,j=rs.unbind(-1);allowed=pm[j]&b["visible"][pos]&measured[localbase[pos]]&measured[di]
       orig=ranks[localbase[pos]].clone();cf=torch.where(allowed,ranks[di],orig)
       delta=torch.where(allowed,orig-ranks[di],torch.zeros_like(orig)).sum(-1)/counts[j].clamp_min(1)
       known=pobs[localbase[pos],j]&pobs[di,j];replaceable=allowed.any(-1)&(counts[j]>0)
       informative=known&replaceable&(delta!=0);ix=informative.nonzero(as_tuple=True)[0]
       cf_features=F.features(torch.where(measured[localbase[pos[ix]]],cf[ix],torch.zeros_like(cf[ix])),torch.from_numpy(mean[ids].copy()),torch.from_numpy(std[ids].copy()))
       groups=[[z for z,k in enumerate(ix.tolist())if keys[k]==key]for key in sorted(set(keys))];groups=[g for g in groups if g]
      else:
       pos=di=j=torch.empty(0,dtype=torch.int64);allowed=b["visible"].new_empty((0,len(ids)))
       orig=cf=ranks.new_empty((0,len(ids)));delta=torch.empty(0,dtype=torch.float32)
       known=replaceable=informative=torch.empty(0,dtype=torch.bool);ix=torch.empty(0,dtype=torch.int64);groups=[]
       cf_features=b["features"].new_empty((0,len(ids),3))
      qa={"coverage":"defined"if bool(informative.any())else"undefined","fixed_rows":len(rs),"informative_rows":int(informative.sum()),"informative_pairs":len(groups),"unknown_proxy_rows":int((~known).sum()),"observed_no_replaceable_rows":int((known&~replaceable).sum()),"exact_delta_tie_rows":int((known&replaceable&(delta==0)).sum()),"fixed_unordered_record_pairs":len(set(keys)),"small_nonzero_delta_rows":int(((delta.abs()<1e-4)&informative).sum()),"aggregation":"mean informative program rows per unordered record pair, then mean pairs","independent_biological_n":None,"biological_success":None,"domain":"owned_source_certificate_v89_002","auxiliary_execution":"fixed CF chunks of 4, nonreentrant checkpoint with RNG preservation"}
      c={"features":cf_features,"visible":b["visible"][pos[ix]].clone(),"recipient_positions":pos[ix].clone(),"program_indices":j[ix].clone(),"delta":delta[ix].clone(),"pair_groups":groups,"queries":torch.from_numpy(queries[seed].queries.copy()),"QA":qa}
      if audit:
       allvisible=b["visible"][pos].clone();allmeasured=measured[localbase[pos]].clone()
       auditc={"base_rows":torch.from_numpy(rows.copy()),"base_local":localbase,"storage_rows":torch.tensor(unique,dtype=torch.int64),"gene_indices":b["ids"],"gene_ids":gene_names,"program_ids":meta.program_ids,"canonical_members":meta.canonical,"mapped_members":meta.mapped,"assay_genes":meta.full_symbols,"storage_ranks":ranks,"measured":measured,"visible":b["visible"],"mean":torch.from_numpy(mean[ids].copy()),"std":torch.from_numpy(std[ids].copy()),"queries":c["queries"],"program_members":pm,"full_member_counts":counts,"proxy_values":pvalues,"proxy_observed":pobs,"plan_rows":rs,"allowed":allowed,"counterfactual_ranks":cf,"original_ranks":orig,"delta_all":delta,"cf_visible_all":allvisible,"cf_measured_all":allmeasured,"observed_all":known,"replaceable_all":replaceable,"informative_mask":informative,"informative_indices":ix,"pair_keys_all":keys,"pair_groups":groups,"cf_features":c["features"],"cf_visible":c["visible"],"recipient_positions":c["recipient_positions"],"program_indices":c["program_indices"],"delta":c["delta"]}
       raw={"base":b,"Cint":auditc}
     return{"certificate_sha256":certsha,"seed":seed,"step":step,"cell":cell,"base":b,"Cint":c,"raw_audit":raw,"original_base_rows_sha256":array_hash(rows),"full_member_denominators_preserved":True}
    return bind, initial
