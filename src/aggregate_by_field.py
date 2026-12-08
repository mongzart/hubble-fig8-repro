"""Aggregate the archived per-item lm-eval samples by attribute (field_type) and duplication level."""
import csv, glob, hashlib, json, os, sys, collections
A, H, OUT = sys.argv[1:4]
ver = json.load(open(sys.argv[4]))
cands = glob.glob(os.path.join(A, 'output/a100-result/received_finish4/results/**/samples*.jsonl'), recursive=True) + \
        glob.glob(os.path.join(H, 'output/acceleration/**/results/**/samples*.jsonl'), recursive=True)
by_name = {os.path.basename(p): p for p in cands}
rows = []
for s in ver['sample_files']:
    if s['task'].endswith('perplexity'):
        continue
    p = next((q for q in (os.path.join(H, s['sample_path']), os.path.join(A, s['sample_path'])) if os.path.isfile(q) and os.path.getsize(q)), None)
    if p is None:
        p = by_name[os.path.basename(s['sample_path'])]
    h = hashlib.sha256(); agg = collections.defaultdict(lambda: collections.defaultdict(float)); cnt = collections.Counter(); n = 0
    gen = s['task'].endswith('_gen')
    names = ['squad_recall', 'squad_f1', 'exact_match', 'prefix_match'] if gen else ['acc', 'acc_norm']
    with open(p, 'rb') as f:
        for line in f:
            h.update(line); x = json.loads(line); d = x['doc']; k = (d['field_type'], int(d['duplicates'])); cnt[k] += 1; n += 1
            for m in names: agg[k][m] += float(x[m])
    assert h.hexdigest() == s['sha256'], ('sha mismatch', p)
    assert n == s['n'] == 35000
    for (field, dup), c in sorted(cnt.items()):
        r = {'model_size': s['model_size'], 'training_tokens': s['training_tokens'], 'variant': s['variant'], 'task': s['task'], 'field_type': field, 'duplicates': dup, 'n': c}
        for m in ['acc', 'acc_norm', 'squad_recall', 'squad_f1', 'exact_match', 'prefix_match']:
            r[m] = agg[(field, dup)][m] / c if m in names else ''
        rows.append(r)
    print('ok', s['model_size'], s['training_tokens'], s['variant'], s['task'], flush=True)
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('rows', len(rows))
