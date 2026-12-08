import pathlib,json,csv,collections,datetime,hashlib
R=pathlib.Path(__file__).resolve().parent;out=R/'output/final_results_20261111';out.mkdir(exist_ok=True);rows=[];ranks=[];files=[];groups=[]
for size,tok,name in [('1B','100B','mps-full'),('1B','500B','mps-full-1b-500b'),('8B','100B','mps-full-8b-100b'),('8B','500B','mps-full-8b-500b')]:
 for marker in sorted((R/'runs'/name).glob('*/complete.json')):
  done=json.loads(marker.read_text());assert done['success'];task=done['task'];variant=done['variant'];sample=R/done['sample_files'][0];vals=collections.defaultdict(list);hits={1:0,5:0,10:0};seen=set();gvals=collections.defaultdict(list);metric='byte_perplexity' if task.endswith('perplexity') else 'squad_recall' if task.endswith('_gen') else 'acc'
  for line in sample.open():
   x=json.loads(line);assert x['doc_id'] not in seen;seen.add(x['doc_id'])
   names=['acc','acc_norm'] if metric=='acc' else ['squad_recall','squad_f1','prefix_match','exact_match'] if metric=='squad_recall' else ['byte_perplexity']
   for k in names:vals[k].append(float(x[k][0])/float(x[k][1]) if k=='byte_perplexity' else float(x[k]))
   g=int(json.loads(x['doc']['meta'])['duplicates']);gvals[g].append(vals[metric][-1])
   if metric=='acc':
    scores=[float(z[0][0]) for z in x['resps']];order=sorted(range(len(scores)),key=lambda i:(-scores[i],i));rank=order.index(int(x['target']))+1
    for k in hits:hits[k]+=rank<=k
  n=len(seen);assert n==(5000 if metric=='byte_perplexity' else 35000)
  source='CUDA A100' if done.get('imported_from_cuda') or (marker.parent/'cuda_provenance.json').exists() else 'MPS Mac'
  row={'model_size':size,'training_tokens':tok,'variant':variant,'task':task,'primary_metric':metric,'n':n,'mean':sum(vals[metric])/n,'acc_norm':sum(vals['acc_norm'])/n if vals.get('acc_norm') else '', 'squad_f1':sum(vals['squad_f1'])/n if vals.get('squad_f1') else '', 'exact_match':sum(vals['exact_match'])/n if vals.get('exact_match') else '', 'prefix_match':sum(vals['prefix_match'])/n if vals.get('prefix_match') else '', 'seconds':done['elapsed_seconds'],'source':source};rows.append(row)
  for g,v in gvals.items():groups.append({'model_size':size,'training_tokens':tok,'variant':variant,'task':task,'metric':metric,'duplicates':g,'n':len(v),'mean':sum(v)/len(v)})
  if metric=='acc':assert hits[1]==sum(vals[metric]);ranks.append({'model_size':size,'training_tokens':tok,'variant':variant,'task':task,'n':n,**{f'R@{k}':hits[k]/n for k in hits}})
  files.append({'task':task,'model_size':size,'training_tokens':tok,'variant':variant,'source':source,'sample_path':str(sample.relative_to(R)),'n':n,'sha256':hashlib.sha256(sample.read_bytes()).hexdigest()})
assert len(rows)==64 and sum(x['n'] for x in rows)==2000000
for name,data in [('all_64_experiments.csv',rows),('all_384_duplicate_groups.csv',groups),('all_32_rank_results.csv',ranks)]:
 with (out/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
comparisons=list(csv.DictReader((R/'runs/fig8-full/paper_comparison.csv').open()));diff={}
for metric in ['acc','squad_recall','byte_perplexity']:
 v=[abs(float(x['local_minus_paper']))*(1 if metric=='byte_perplexity' else 100) for x in comparisons if x['metric']==metric];import statistics;diff[metric]={'n':len(v),'median':statistics.median(v),'maximum':max(v)}
meta={'completed_at_kst':datetime.datetime.now().astimezone().isoformat(),'experiments':64,'sample_evaluations':2000000,'groups':len(groups),'rank_rows':len(ranks),'source_counts':dict(collections.Counter(x['source'] for x in rows)),'paper_comparison':diff,'sample_files':files};(out/'verified_final_data.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
# Reflect imported completion in stopped queue state without starting any model.
p=R/'runs/mps-full-8b-500b/checkpoint.json';s=json.loads(p.read_text());s['completed']=[json.loads(x.read_text()) for x in sorted(p.parent.glob('*/complete.json'))];s.update(phase='complete_validated',completed_runs=16,full_fig8_reproduction_complete=True,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());p.write_text(json.dumps(s,indent=2)+'\n');qp=R/'checkpoints/010_full_suite_live.json';q=json.loads(qp.read_text());q.update(phase='complete_validated',completed_runs=64,full_fig8_reproduction_complete=True,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());qp.write_text(json.dumps(q,indent=2)+'\n');(R/'checkpoints/051_all_results_finalized.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in meta.items() if k!='sample_files'},ensure_ascii=False))
