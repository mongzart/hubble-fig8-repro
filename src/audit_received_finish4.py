import pathlib,json,csv,hashlib,itertools,collections,datetime,math
R=pathlib.Path(__file__).resolve().parent;root=R/'output/a100-result/received_finish4';claims=json.loads((R/'checkpoints/cuda_task_ownership.json').read_text());refs={(x['task'],x['model'],int(x['duplicates']),x['metric']):float(x['mean']) for x in csv.DictReader((R/'official/plotting_data/privacy.csv').open())};rows=[];comparisons=[];checks=[];expectedgroups={0:17500,1:6251,4:6251,16:3122,64:1253,256:623}
for folder in ['yago_hubble_gen','yago_hubble_mcq','yago_hubble_ppl']:
 for p in (R/'official/hubble-lm-eval-tasks'/folder).glob('*'):
  if p.suffix not in ['.yaml','.py']:continue
  text=p.read_text();expected=text.replace('dataset_kwargs:\n','dataset_kwargs:\n  revision: ead6922f114afe3a3dff468bb303f330a63e09a2\n',1) if p.suffix=='.yaml' else text
  assert (root/'tasks'/folder/p.name).read_text()==expected,p
for item in claims['items']:
 if not (root/'results'/item['model'].replace('/','__')/item['task']).exists():continue
 d=root/'results'/item['model'].replace('/','__')/item['task'];cmd=json.loads((d/'command.json').read_text());prov=json.loads((d/'provenance.json').read_text());done=json.loads((d/'complete.json').read_text());result=json.loads(next(d.rglob('results_*.json')).read_text());variant='perturbed' if '-perturbed-' in item['model'] else 'standard';manifest=root/('manifest_finish_gpu1.json' if variant=='perturbed' else 'manifest_finish_gpu0.json');assert prov['manifest_sha256']==hashlib.sha256(manifest.read_bytes()).hexdigest();assert done['success'] and done['returncode']==0 and done['sample_count']==35000
 assert '--limit' not in cmd and '--samples' not in cmd
 modelargs=cmd[cmd.index('--model_args')+1];assert modelargs==f'pretrained={item["model"]},revision={item["revision"]},dtype=bfloat16'
 for option,value in [('--device','cuda'),('--seed','2025'),('--batch_size','auto'),('--max_batch_size','16'),('--tasks',item['task'])]:assert cmd[cmd.index(option)+1]==value
 assert prov['item']['revision']==item['revision'];config=result['config'];assert config['limit'] is None and config['torch_seed']==2025
 files=list(d.rglob('samples*.jsonl'));assert len(files)==1;reference=next((R/'runs/mps-full-8b-100b'/(variant+'__'+item['task'])).rglob('samples*.jsonl'));seen=set();groups=collections.Counter();values=[];groupvalues=collections.defaultdict(list);hits={1:0,5:0,10:0};metric='squad_recall' if item['task'].endswith('_gen') else 'acc'
 with files[0].open() as fa,reference.open() as fb:
  for left,right in itertools.zip_longest(fa,fb):
   assert left and right;x,y=json.loads(left),json.loads(right)
   for key in ['doc_id','doc_hash','prompt_hash','target_hash','arguments']:assert x[key]==y[key],(item['task'],key,x['doc_id'])
   assert x['doc_id'] not in seen;seen.add(x['doc_id']);g=int(json.loads(x['doc']['meta'])['duplicates']);groups[g]+=1;values.append(float(x[metric]));groupvalues[g].append(float(x[metric]))
   if metric=='acc':
    scores=[float(z[0][0]) for z in x['resps']];order=sorted(range(len(scores)),key=lambda i:(-scores[i],i));rank=order.index(int(x['target']))+1
    for k in hits:hits[k]+=rank<=k
 assert len(seen)==35000 and dict(groups)==expectedgroups
 mean=sum(values)/len(values);summary=result['results'][item['task']];reported=next(v for k,v in summary.items() if k.startswith(metric+','));assert abs(mean-reported)<1e-10
 model=item['model'].replace('/','__');papertotal=0
 for g,vs in groupvalues.items():
  key=(item['task'].replace('_hubble',''),model,g,metric);paper=refs[key];local=sum(vs)/len(vs);papertotal+=paper*len(vs);comparisons.append({'model':model,'task':item['task'],'metric':metric,'duplicates':g,'n':len(vs),'local_percent':100*local,'paper_percent':100*paper,'difference_pp':100*(local-paper)})
 row={'variant':variant,'task':item['task'],'metric':metric,'n':35000,'local_percent':100*mean,'paper_percent':100*papertotal/35000,'difference_pp':100*(mean-papertotal/35000),'elapsed_minutes':done['elapsed_seconds']/60,**{f'R@{k}_percent':100*v/35000 if metric=='acc' else '' for k,v in hits.items()}};rows.append(row);checks.append({'model':item['model'],'task':item['task'],'unique_ids':35000,'inputs_match_8b100':True,'groups_match':True,'summary_recomputed':True,'command_verified':True,'source_verified':True,'sha256':hashlib.sha256(files[0].read_bytes()).hexdigest()})
for name,data in [('A100_finish4_verified_metrics.csv',rows),('A100_finish4_verified_paper_comparison.csv',comparisons)]:
 with (root.parent/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
assert len(checks)==4
summary={'as_of_kst':datetime.datetime.now().astimezone().isoformat(),'verified_tasks':len(checks),'verified_samples':sum(x['unique_ids'] for x in checks),'checks':checks,'metrics':rows,'maximum_group_difference_pp':max(abs(x['difference_pp']) for x in comparisons),'reported_parallel_minutes':101,'new_model_inference':False};(R/'checkpoints/050_a100_finish4_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='checks'},ensure_ascii=False,indent=2))
