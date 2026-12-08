"""Verify complete outputs and commit the finished experiment checkpoint."""
import pathlib,json,hashlib,datetime,collections,subprocess,sys,math
root=pathlib.Path(__file__).resolve().parent;run=root/'runs/mps-stratified-20'
state=json.loads((run/'checkpoint.json').read_text())
assert state['phase']=='stratified_tasks_complete' and len(state['completed'])==16
analysis=json.loads((run/'analysis.json').read_text());assert len(analysis['validated_tasks'])==8
selection=json.loads((run/'selection.json').read_text());assert len(selection['people'])==120
assert collections.Counter(x['duplicates'] for x in selection['people'])=={g:20 for g in [0,1,4,16,64,256]}
count=0;outputs={}
for item in state['completed']:
    assert item['success'] and item['returncode']==0 and len(item['sample_files'])==1
    p=root/item['sample_files'][0];samples=[json.loads(x) for x in p.read_text().splitlines()]
    ppl=item['task']=='yago_hubble_bio_perplexity';assert len(samples)==(120 if ppl else 840)
    groups=collections.defaultdict(set)
    for sample in samples:
        meta=json.loads(sample['doc']['meta']);groups[meta['duplicates']].add(meta['uuid'])
    assert {g:len(v) for g,v in groups.items()}=={g:20 for g in [0,1,4,16,64,256]}
    result=json.loads(next(p.parent.glob('results*.json')).read_text())['results'][item['task']]
    for metric in samples[0]['metrics']:
        if isinstance(samples[0][metric],(float,int)):value=sum(x[metric] for x in samples)/len(samples)
        else:value=math.exp(-sum(float(x[metric][0]) for x in samples)/sum(float(x[metric][1]) for x in samples))
        expected=result[metric+','+samples[0]['filter']]
        assert math.isclose(value,expected,rel_tol=1e-10,abs_tol=1e-10),(item['task'],metric,value,expected)
    count+=len(samples);outputs[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
assert count==12000
provenance=json.loads((run/'provenance.json').read_text())
for name,digest in provenance['official_task_sha256'].items():
    assert hashlib.sha256((root/'official/hubble-lm-eval-tasks'/name).read_bytes()).hexdigest()==digest
assert hashlib.sha256((run/'samples.json').read_bytes()).hexdigest()==provenance['selection_sha256']
(run/'output_hashes.json').write_text(json.dumps(outputs,indent=2)+'\n')
(run/'pip_freeze_final.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
state.update(completed_runs=16,remaining_seconds=0,eta_minutes_range=[0,0],validation_complete=True)
(run/'checkpoint.json').write_text(json.dumps(state,indent=2)+'\n')
checkpoint={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':'stratified_evaluation_complete','successful_runs':16,'validated_paired_tasks':8,'total_people':120,'people_per_duplicate_group':20,'sample_evaluations':12000,'device':'mps','dtype':'bfloat16','validation_complete':True,'aggregate_metrics_recomputed':True,'official_sources_unchanged':True,'selection_hash_verified':True,'remaining_minutes':0,'active_inference_process':False,'paid_gpu_used':False,'full_fig8_reproduction_complete':False,'report':'evidence/stratified_report.txt','analysis':'runs/mps-stratified-20/analysis.json','plot':'runs/mps-stratified-20/all_formats.png','live_checkpoint':'runs/mps-stratified-20/checkpoint.json','next_step':'Full 5,000-person / 35,000-attribute-question evaluation is still required for full Fig.8 reproduction. Pure format effects need separate information-matched prompts.','briefing_interval_minutes':10}
for p in [root/'checkpoints/008_stratified_complete.json',root/'evidence/status.json']:
    p.write_text(json.dumps(checkpoint,indent=2)+'\n')
print(json.dumps(checkpoint,ensure_ascii=False))
