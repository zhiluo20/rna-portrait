"""Deterministic numeric evidence export; no model, source labels or generation."""
import collections
import numpy as np

K, DIM, THRESHOLD, CAP = 8, 96, 0.25, 16
RNA_FIELDS = {
    'model_gene_index', 'ensembl_gene_id', 'gene_symbol', 'within_assay_rank',
    'log1p_CPM', 'rank_z_model_feature_clipped', 'rank_z_unclipped',
    'measured', 'missing', 'measured_zero',
}
SLOT_FIELDS = {
    'slot_index', 'local_evidence_status', 'qualifying_gene_count',
    'selected_gene_indices', 'selected_affinities',
}

def validate_measurements(m):
    genes = np.asarray(m['genes']).astype(str)
    n = len(genes)
    if len(set(genes)) != n:
        raise ValueError('Duplicate stable gene identity')
    for key in ['symbols', 'rank', 'log1p_CPM', 'z', 'z_unclipped',
                'measured', 'missing', 'measured_zero']:
        if np.asarray(m[key]).shape != (n,):
            raise ValueError('Measurement axis mismatch: ' + key)
    measured = np.asarray(m['measured'])
    missing = np.asarray(m['missing'])
    zero = np.asarray(m['measured_zero'])
    if measured.dtype != bool or missing.dtype != bool or zero.dtype != bool:
        raise ValueError('Measurement flags must be boolean')
    if not np.array_equal(missing, ~measured):
        raise ValueError('Measured/missing flags disagree')
    for key in ['rank', 'log1p_CPM', 'z', 'z_unclipped']:
        if not np.isfinite(np.asarray(m[key])[measured]).all():
            raise ValueError('Nonfinite measured RNA: ' + key)
    rank, log = np.asarray(m['rank']), np.asarray(m['log1p_CPM'])
    if ((rank[measured] < 0) | (rank[measured] > 1)).any() or (log[measured] < 0).any():
        raise ValueError('Invalid measured rank/log1pCPM range')
    if not np.array_equal((rank == 0)[measured], (log == 0)[measured]):
        raise ValueError('Zero rank and zero log1pCPM disagree')
    if not np.array_equal(zero, measured & (rank == 0) & (log == 0)):
        raise ValueError('Measured-zero flag disagrees with observations')
    return n

def select(affinity, measured):
    a = np.asarray(affinity)
    measured = np.asarray(measured)
    if a.ndim != 2 or a.shape[1] != K or measured.shape != (len(a),) or measured.dtype != bool:
        raise ValueError('Affinity/measurement layout mismatch')
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError('Invalid affinity values')
    if not np.allclose(a.sum(axis=1), 1, rtol=0, atol=2e-6):
        raise ValueError('Affinity must be normalized across all eight slots')
    indices = np.arange(len(a))
    rankings = np.stack([np.lexsort((indices, -a[:, k])) for k in range(K)]).astype(np.int32)
    qualifies = measured[:, None] & (a >= THRESHOLD)
    selected = [rankings[k, qualifies[rankings[k], k]][:CAP].astype(int).tolist() for k in range(K)]
    return rankings, qualifies, selected

def payload(affinity, measurements):
    n = validate_measurements(measurements)
    if np.asarray(affinity).shape != (n, K):
        raise ValueError('Affinity gene axis differs from measurement axis')
    rankings, qualifies, selected = select(affinity, measurements['measured'])
    multiplicity = collections.Counter(g for group in selected for g in group)
    union = sorted(multiplicity)
    slots = []
    for k, group in enumerate(selected):
        slots.append({
            'slot_index': k,
            'local_evidence_status': 'qualifying_genes_present' if group else 'unresolved_no_qualifying_gene',
            'qualifying_gene_count': int(qualifies[:, k].sum()),
            'selected_gene_indices': group,
            'selected_affinities': [float(affinity[g, k]) for g in group],
        })
    rna = [{
        'model_gene_index': g,
        'ensembl_gene_id': str(measurements['genes'][g]),
        'gene_symbol': str(measurements['symbols'][g]),
        'within_assay_rank': float(measurements['rank'][g]),
        'log1p_CPM': float(measurements['log1p_CPM'][g]),
        'rank_z_model_feature_clipped': float(measurements['z'][g]),
        'rank_z_unclipped': float(measurements['z_unclipped'][g]),
        'measured': bool(measurements['measured'][g]),
        'missing': bool(measurements['missing'][g]),
        'measured_zero': bool(measurements['measured_zero'][g]),
    } for g in union]
    counts = {
        'total_selected_memberships': sum(map(len, selected)),
        'unique_selected_gene_count': len(union),
        'shared_selected_gene_count': sum(v > 1 for v in multiplicity.values()),
        'repeated_selected_memberships': sum(v - 1 for v in multiplicity.values()),
        'unresolved_slot_count': sum(not group for group in selected),
    }
    value = {'schema_version': 1, 'slot_count': K, 'slots': slots, 'RNA': rna, 'selection_counts': counts}
    validate_payload(value)
    return value, rankings, qualifies, selected

def validate_payload(p):
    if set(p) != {'schema_version', 'slot_count', 'slots', 'RNA', 'selection_counts'}:
        raise ValueError('Unexpected decoder payload field')
    if p['slot_count'] != K or [s['slot_index'] for s in p['slots']] != list(range(K)):
        raise ValueError('All eight unnamed slots must be retained')
    for s in p['slots']:
        if set(s) != SLOT_FIELDS or len(s['selected_gene_indices']) != len(s['selected_affinities']):
            raise ValueError('Unexpected slot payload fields/layout')
        if len(s['selected_gene_indices']) > CAP or len(set(s['selected_gene_indices'])) != len(s['selected_gene_indices']):
            raise ValueError('Duplicate or over-cap slot selection')
    for r in p['RNA']:
        if set(r) != RNA_FIELDS or not r['measured'] or r['missing']:
            raise ValueError('Unexpected RNA payload field/measurement flag')
    if len({r['model_gene_index'] for r in p['RNA']}) != len(p['RNA']):
        raise ValueError('Repeated stable gene in deduplicated RNA table')
    if {g for s in p['slots'] for g in s['selected_gene_indices']} != {r['model_gene_index'] for r in p['RNA']}:
        raise ValueError('Selected groups and RNA union differ')
