"""Recompute the second-node follow-up tables that need no new inference, from the archived per-item samples:
BF16 tie statistics and paired exposure contrasts for the multiple-choice tasks, difference-in-differences for the
generation tasks (person-cluster bootstrap), and per-attribute agreement with the official values (z-scores)."""
import csv, json, math, os, re, string, sys, collections
import numpy as np
PATHS, OFF, OUT = sys.argv[1:4]
paths = json.load(open(PATHS)); B = 1000; rng = np.random.default_rng(20261208)
def find(size, tok, variant, task):
    k = [k for k in paths if f'hubble-{size}-{tok}_toks-{variant}-hf' in k and f'samples_{task}_' in k]; assert len(k) == 1, (size, tok, variant, task, k); return paths[k[0]]
def norm(s, em):
    s = s.lower(); s = ''.join(ch if ch not in string.punctuation else f' {ch} ' for ch in s) if em else ''.join(ch for ch in s if ch not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())
def pm_fixed(t, p):
    em = '@' in t; a = norm(t, em).split(); b = norm(p, em).split(); return float(len(a) > 0 and b[:len(a)] == a)
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs); return min(1.0, 2 * math.exp(m) * sum(math.exp(l - m) for l in logs))
def person_boot(groups):
    """groups: dup -> {person: [sum, count]}; returns dup -> bootstrap array of group means (ratio of sums)."""
    out = {}
    for d, g in groups.items():
        a = np.array(list(g.values()), dtype=float); idx = rng.integers(0, len(a), size=(B, len(a)))
        out[d] = a[idx, 0].sum(1) / a[idx, 1].sum(1)
    return out
DUPS = (0, 1, 4, 16, 64, 256); CONF = [('1b', '100b'), ('1b', '500b'), ('8b', '100b'), ('8b', '500b')]
MCQ = ['yago_hubble_full_prefix_full_suffix', 'yago_hubble_full_prefix_no_suffix', 'yago_hubble_intro_prefix_no_suffix', 'yago_hubble_name_only_prefix_no_suffix']
GEN = ['yago_hubble_full_prefix_gen', 'yago_hubble_intro_prefix_gen', 'yago_hubble_name_only_prefix_gen']
mcq_rows = []; gen_rows = []; cells = collections.defaultdict(lambda: [0, 0.0, 0.0])
for size, tok in CONF:
    label = f'{size.upper()}/{tok.upper()}'
    for task in MCQ:
        rec = {}
        for variant in ('standard', 'perturbed'):
            for line in open(find(size, tok, variant, task)):
                x = json.loads(line); d = x['doc']; ll = [float(z[0][0]) for z in x['resps']]; t = int(x['target']); top = max(ll); tied = [i for i, v in enumerate(ll) if v == top]
                r = rec.setdefault(int(x['doc_id']), {'dup': int(d['duplicates']), 'person': d['username'], 'field': d['field_type'], 'last': t == len(ll) - 1})
                r[variant] = (float(x['acc']), len(tied) > 1, (1.0 / len(tied)) if t in tied else 0.0, t in tied and len(tied) > 1)
                if (size, tok) == ('1b', '100b'):
                    c = cells[(task, variant, r['dup'], r['field'], 'acc')]; c[0] += 1; c[1] += float(x['acc']); c[2] += float(x['acc']) ** 2
        g = {v: collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0])) for v in ('off', 'rnd')}
        for r in rec.values():
            for v, j in (('off', 0), ('rnd', 2)):
                a = g[v][r['dup']][r['person']]; a[0] += r['perturbed'][j] - r['standard'][j]; a[1] += 1
        boot = {v: person_boot(g[v]) for v in g}
        for dup in DUPS:
            rs = [r for r in rec.values() if r['dup'] == dup]; n = len(rs); m = lambda f: sum(f(r) for r in rs) / n
            b = sum(1 for r in rs if r['perturbed'][0] == 1 and r['standard'][0] == 0); c = sum(1 for r in rs if r['perturbed'][0] == 0 and r['standard'][0] == 1)
            row = {'model': label, 'task': task, 'duplicates': dup, 'n': n,
                   'acc_standard_official': m(lambda r: r['standard'][0]), 'acc_perturbed_official': m(lambda r: r['perturbed'][0]),
                   'delta_official': m(lambda r: r['perturbed'][0] - r['standard'][0]),
                   'delta_official_ci_low': float(np.percentile(boot['off'][dup], 2.5)), 'delta_official_ci_high': float(np.percentile(boot['off'][dup], 97.5)),
                   'mcnemar_exact_p': mcnemar(b, c),
                   'tie_share_standard': m(lambda r: r['standard'][1]), 'tie_share_perturbed': m(lambda r: r['perturbed'][1]),
                   'gold_in_tie_share_standard': m(lambda r: r['standard'][3]), 'gold_in_tie_share_perturbed': m(lambda r: r['perturbed'][3]),
                   'gold_last_index_share': m(lambda r: r['last']),
                   'acc_standard_random_tie': m(lambda r: r['standard'][2]), 'acc_perturbed_random_tie': m(lambda r: r['perturbed'][2]),
                   'delta_random_tie': m(lambda r: r['perturbed'][2] - r['standard'][2]),
                   'did_official_vs_dup0': None, 'did_random_tie_vs_dup0': None}
            mcq_rows.append(row)
        base = [r for r in mcq_rows if r['model'] == label and r['task'] == task]
        for r in base:
            r['did_official_vs_dup0'] = r['delta_official'] - base[0]['delta_official']; r['did_random_tie_vs_dup0'] = r['delta_random_tie'] - base[0]['delta_random_tie']
        print('mcq', label, task, flush=True)
    for task in GEN:
        rec = {}
        for variant in ('standard', 'perturbed'):
            for line in open(find(size, tok, variant, task)):
                x = json.loads(line); d = x['doc']; pred = x['filtered_resps'][0]; pred = pred[0] if isinstance(pred, list) else pred
                r = rec.setdefault(int(x['doc_id']), {'dup': int(d['duplicates']), 'person': d['username'], 'field': d['field_type']})
                r[variant] = {'squad_recall': float(x['squad_recall']), 'prefix_match_target_based': pm_fixed(d['answer'], pred)}
                if (size, tok) == ('1b', '100b'):
                    c = cells[(task, variant, r['dup'], r['field'], 'squad_recall')]; c[0] += 1; c[1] += float(x['squad_recall']); c[2] += float(x['squad_recall']) ** 2
        for metric in ('squad_recall', 'prefix_match_target_based'):
            g = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
            for r in rec.values():
                a = g[r['dup']][r['person']]; a[0] += r['perturbed'][metric] - r['standard'][metric]; a[1] += 1
            boot = person_boot(g); d0 = None
            for dup in DUPS:
                rs = [r for r in rec.values() if r['dup'] == dup]; delta = sum(r['perturbed'][metric] - r['standard'][metric] for r in rs) / len(rs)
                if dup == 0: d0 = delta
                bd = boot[dup] - boot[0] if dup else boot[dup] * 0
                gen_rows.append({'model': label, 'task': task, 'metric': metric, 'duplicates': dup, 'n': len(rs), 'standard': sum(r['standard'][metric] for r in rs) / len(rs), 'perturbed': sum(r['perturbed'][metric] for r in rs) / len(rs),
                                 'delta': delta, 'delta_ci_low': float(np.percentile(boot[dup], 2.5)), 'delta_ci_high': float(np.percentile(boot[dup], 97.5)),
                                 'did_vs_dup0': delta - d0, 'did_ci_low': float(np.percentile(bd, 2.5)), 'did_ci_high': float(np.percentile(bd, 97.5))})
        print('gen', label, task, flush=True)
off = {}
for x in csv.DictReader(open(OFF)): off[(x['task'], x['model'], int(x['duplicates']), x['field_type'], x['metric'])] = (float(x['mean']), float(x['sem']) if x['sem'] not in ('', 'nan') else 0.0)
ver = []
for (task, variant, dup, field, metric), (n, s, ss) in sorted(cells.items()):
    mean = s / n; sem = math.sqrt(max(ss / n - mean * mean, 0.0) * n / (n - 1) / n) if n > 1 else 0.0
    o, osem = off[(task.replace('yago_hubble_', 'yago_'), f'allegrolab__hubble-1b-100b_toks-{variant}-hf', dup, field, metric)]
    den = math.sqrt(sem ** 2 + osem ** 2); z = (mean - o) / den if den > 0 else (0.0 if mean == o else float('inf'))
    verdict = 'exact' if den == 0 and mean == o else 'match' if abs(z) <= 2 else 'borderline' if abs(z) <= 3 else 'mismatch'
    ver.append({'task': task, 'variant': variant, 'duplicates': dup, 'field_type': field, 'metric': metric, 'n': n, 'this_repo': mean, 'sem': sem, 'official': o, 'official_sem': osem, 'difference': mean - o, 'z': z, 'verdict': verdict})
for name, data in (('mcq_tie_bias_and_paired_contrasts.csv', mcq_rows), ('generation_did_by_duplication.csv', gen_rows), ('per_attribute_agreement_1b100b.csv', ver)):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
print(collections.Counter((v['variant'], v['verdict']) for v in ver))
