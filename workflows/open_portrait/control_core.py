"""Pure standard-library evidence controls. No model, data files, or biological labels."""
import collections, hashlib, json, random

def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def common_budget(native_groups,cap=64):
    # One profile's complete 18-model selections for exactly one readout, not any outcome.
    if len(native_groups)!=18:raise ValueError('All 18 model selections required for one readout')
    return min([cap]+[len({g for row in group for g in row}) for group in native_groups])

def truncate_union(groups,scores,budget):
    union=sorted({g for row in groups for g in row})
    if budget<0 or budget>len(union):raise ValueError('Invalid matched budget')
    # strongest original eligible selected edge; index resolves exact score ties
    strength={g:max(float(scores[g][k]) for k,row in enumerate(groups) if g in row) for g in union}
    chosen=set(sorted(union,key=lambda g:(-strength[g],g))[:budget])
    # No added evidence, no filling, no new ranking within a group.
    out=[sorted(g for g in row if g in chosen) for row in groups]
    assert len({g for row in out for g in row})==budget
    return out

def degree_randomize(groups,key):
    original=[set(x) for x in groups];out=[set(x) for x in groups]
    if len(out)!=8 or any(len(x)!=len(groups[k]) for k,x in enumerate(out)):raise ValueError('Expected 8 simple groups')
    memberships=sum(map(len,out));seed=int(hashlib.sha256(('geo-v7-group-control:'+key).encode()).hexdigest()[:16],16)
    rng=random.Random(seed);swaps=0;attempts=100*max(1,memberships)
    for _ in range(attempts):
        a,b=rng.sample(range(8),2);aa=sorted(out[a]-out[b]);bb=sorted(out[b]-out[a])
        if not aa or not bb:continue
        x=rng.choice(aa);y=rng.choice(bb)
        out[a].remove(x);out[a].add(y);out[b].remove(y);out[b].add(x);swaps+=1
    result=[sorted(x) for x in out]
    assert list(map(len,result))==list(map(len,groups))
    assert collections.Counter(g for row in result for g in row)==collections.Counter(g for row in groups for g in row)
    return result,{'attempts':attempts,'successful_swaps':swaps,'different_from_original':out!=original,'random_seed':seed,'same_row_sizes_and_per_gene_multiplicity':True,'degenerate_or_unchanged':out==original,'exact_uniform_distribution_claim':False}

PROMPT='''Write a concise, integrated molecular portrait of this anonymous human bulk RNA sample using only the measured RNA table below. Use open prose without a predetermined state list. Describe complementary transcriptional patterns only when supported; do not repeat the same observation. Name only genes present in the table. Distinguish observed ranks from tentative interpretations. Do not infer donor age, sex, diagnosis, treatment, exposure history, sample preparation or tissue composition. RNA abundance does not prove biological activity or cell identity. Ranks refer to the common measured gene universe. z is a signed standardized rank relative to heterogeneous source-training studies, not matched-control differential expression. The measured_zero flag is 1 only for an observed zero; zero is not a missing measurement. An omitted gene is not evidence of absence. If groups are supplied, they are anonymous computational memberships and may overlap; they are not named biological states, confidence values, cell types or evidence of activity. Integrate the evidence across groups without counting groups as independent states. If the table is empty, say that a sample-specific portrait cannot be inferred.\n\n'''

def render(table,groups):
    # Global IDs and full precision remain sidecar-only. Local 1-based row
    # references preserve duplicate symbols without exposing model indices.
    ids=[int(r['id']) for r in table]
    if ids!=sorted(ids) or len(ids)!=len(set(ids)):raise ValueError('Canonical unique model-gene-index order required')
    row_index={g:i+1 for i,g in enumerate(ids)}
    lines=['gene\trank\tz\tmeasured_zero']
    for row in table:
        gene=str(row['gene'])
        if any(c in gene for c in '\t\r\n'):raise ValueError('Invalid gene symbol in compact table')
        lines.append(f"{gene}\t{float(row['rank']):.3f}\t{float(row['z']):.2f}\t{int(bool(row['measured_zero']))}")
    if not table:lines.append('(no measurements supplied)')
    if groups is not None:
        if len(groups)!=8:raise ValueError('Exactly eight unnamed ordinal slots required')
        lines.extend(['','unnamed groups: local RNA table row numbers, 1-based; empty means unresolved'])
        for k,group in enumerate(groups,1):
            if len(group)!=len(set(group)) or not set(group)<=set(ids):raise ValueError('Invalid group membership')
            positions=[str(row_index[g]) for g in sorted(group)]
            lines.append('slot_'+str(k)+'\t'+(','.join(positions) if positions else '[]'))
    return PROMPT+'\n'.join(lines)+'\n'

def synthetic_test():
    groups=[[0,1,2],[2,3],[4],[],[0,4],[5],[],[1,5]]
    scrambled,qa=degree_randomize(groups,'fixture')
    assert scrambled!=groups and qa['same_row_sizes_and_per_gene_multiplicity']
    assert degree_randomize(groups,'fixture')==(scrambled,qa)
    empty=[[] for _ in range(8)];r,q=degree_randomize(empty,'empty');assert r==empty and q['degenerate_or_unchanged']
    assert common_budget([groups]*18)==6 and common_budget([groups]*17+[empty])==0
    score=[[float(g+k) for k in range(8)] for g in range(6)]
    t=truncate_union(groups,score,3);assert len({g for row in t for g in row})==3
    assert all(set(t[k])<=set(groups[k]) for k in range(8))
    table=[{'id':3,'gene_id':'ENSG_PRIVATE','gene':'GENE_A','rank':0.987654,'z':-1.2345,'measured':True,'measured_zero':False},{'id':91,'gene_id':'ENSG_PRIVATE_2','gene':'GENE_B','rank':0.0,'z':2.71828,'measured':True,'measured_zero':True}]
    rendered=render(table,[[3],[91],[],[],[],[],[],[]])
    assert 'GENE_A\t0.988\t-1.23\t0' in rendered and 'GENE_B\t0.000\t2.72\t1' in rendered
    assert 'ENSG_PRIVATE' not in rendered and '0.987654' not in rendered and 'slot_1\t1' in rendered and 'slot_2\t2' in rendered
    assert rendered.split('unnamed groups:')[0].strip()==render(table,None).strip()
    return {'passed':True,'checks':['same row sizes','same per-gene multiplicities','deterministic fixed randomization','degenerate random control retained','common budget uses all 18 cells independently per readout','zero budget retained','trim never adds evidence','compact table precision and zero flag','global identity and full precision excluded from prompt','groups use local row indices','canonical and flat share exact rendered RNA table'],'real_model_imports':0,'real_target_forward_passes':0}
