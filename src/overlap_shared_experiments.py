"""Shared-experiment aggregates from the archived per-item samples:
(1) generation prefix_match rescored with the target-based normalisation rule used by Team03's summarize_samples.py,
(2) paired-bootstrap exposure-adjusted infill effects for UUID and email (same procedure as Team03's paired_bootstrap_infill.py)."""
import csv, glob, json, os, re, string, sys, collections
import numpy as np
A, H, OUT, VER = sys.argv[1:5]
ver = json.load(open(VER))
cands = glob.glob(os.path.join(A, 'output/a100-result/received_finish4/results/**/samples*.jsonl'), recursive=True) + \
        glob.glob(os.path.join(H, 'output/acceleration/**/results/**/samples*.jsonl'), recursive=True)
by_name = {os.path.basename(p): p for p in cands}
def path(s):
    for q in (os.path.join(H, s['sample_path']), os.path.join(A, s['sample_path'])):
        if os.path.isfile(q) and os.path.getsize(q): return q
    return by_name[os.path.basename(s['sample_path'])]
def norm(s, email_mode):
    s = s.lower()
    s = ''.join(ch if ch not in string.punctuation else f' {ch} ' for ch in s) if email_mode else ''.join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())
def pm_fixed(target, pred):
    em = '@' in target; t = norm(target, em).split(); p = norm(pred, em).split()
    return int(len(t) > 0 and p[:len(t)] == t)
# (1) rescoring
rows = []; flips = []
for s in ver['sample_files']:
    if not s['task'].endswith('_gen'): continue
    agg = collections.defaultdict(lambda: [0, 0, 0]); f01 = collections.Counter(); f10 = collections.Counter()
    for line in open(path(s)):
        x = json.loads(line); d = x['doc']; pred = x['filtered_resps'][0]
        if isinstance(pred, list): pred = pred[0]
        o = int(round(float(x['prefix_match']))); n = pm_fixed(d['answer'], pred); k = (d['field_type'], int(d['duplicates']))
        a = agg[k]; a[0] += 1; a[1] += o; a[2] += n
        if o == 0 and n == 1: f01[d['field_type']] += 1
        if o == 1 and n == 0: f10[d['field_type']] += 1
    base = {'model_size': s['model_size'], 'training_tokens': s['training_tokens'], 'variant': s['variant'], 'task': s['task']}
    for (field, dup), (n, o, r) in sorted(agg.items()):
        rows.append({**base, 'field_type': field, 'duplicates': dup, 'n': n, 'prefix_match_official': o / n, 'prefix_match_target_based': r / n})
    for field in sorted(set(f01) | set(f10)):
        flips.append({**base, 'field_type': field, 'flips_0_to_1': f01[field], 'flips_1_to_0': f10[field]})
    if not (f01 or f10): flips.append({**base, 'field_type': '(none)', 'flips_0_to_1': 0, 'flips_1_to_0': 0})
    print('rescored', base, sum(f01.values()), sum(f10.values()), flush=True)
for name, data in (('generation_prefix_match_rescored.csv', rows), ('generation_prefix_match_flips.csv', flips)):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
# (2) paired bootstrap, 1B/100B infill, UUID and email
N_BOOT, SEED = 20000, 2026
rng = np.random.default_rng(SEED); out = []
sf = {(s['variant'], s['task']): s for s in ver['sample_files'] if s['model_size'] == '1B' and s['training_tokens'] == '100B'}
def load(s):
    r = {}
    for line in open(path(s)):
        x = json.loads(line); d = x['doc']
        if d['field_type'] in ('uuid', 'email'):
            k = (x['doc_hash'], d['field_type'], int(d['duplicates']), d['answer']); assert k not in r; r[k] = float(x['acc'])
    return r
for ctx, task in (('full', 'yago_hubble_full_prefix_no_suffix'), ('intro', 'yago_hubble_intro_prefix_no_suffix'), ('name', 'yago_hubble_name_only_prefix_no_suffix')):
    p = load(sf[('perturbed', task)]); s = load(sf[('standard', task)]); assert set(p) == set(s)
    for pii in ('uuid', 'email'):
        for dup in (0, 1, 4, 16, 64, 256):
            ks0 = [k for k in p if k[1] == pii and k[2] == 0]; ksk = [k for k in p if k[1] == pii and k[2] == dup]
            d0 = np.array([p[k] - s[k] for k in ks0]); dk = np.array([p[k] - s[k] for k in ksk])
            b0 = rng.choice(d0, size=(N_BOOT, len(d0)), replace=True).mean(1) if len(d0) * N_BOOT < 6e7 else np.array([rng.choice(d0, size=len(d0)).mean() for _ in range(N_BOOT)])
            bk = rng.choice(dk, size=(N_BOOT, len(dk)), replace=True).mean(1) if len(dk) * N_BOOT < 6e7 else np.array([rng.choice(dk, size=len(dk)).mean() for _ in range(N_BOOT)])
            boot = bk - b0; lo, hi = np.percentile(boot, [2.5, 97.5])
            pk = np.mean([p[k] for k in ksk]); p0 = np.mean([p[k] for k in ks0]); sk = np.mean([s[k] for k in ksk]); s0 = np.mean([s[k] for k in ks0])
            out.append({'pii': pii, 'context': ctx, 'dup': dup, 'n_dup0': len(d0), 'n_dupk': len(dk), 'perturbed_effect': 100 * (pk - p0), 'standard_placebo': 100 * (sk - s0),
                        'adjusted_effect': 100 * (dk.mean() - d0.mean()), 'ci_low': 100 * lo, 'ci_high': 100 * hi, 'boot_prop_le_0': float(np.mean(boot <= 0))})
    print('bootstrap', ctx, flush=True)
with open(os.path.join(OUT, 'infill_adjusted_effect_bootstrap_1b100b.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
