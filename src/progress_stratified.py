"""Record measured progress and an explicitly provisional remaining-time range."""
import collections,datetime,json,pathlib,statistics
root=pathlib.Path(__file__).resolve().parent
run=root/'runs/mps-stratified-20'
s=json.loads((run/'checkpoint.json').read_text())
def kind(task):return 'gen' if task.endswith('_gen') else 'ppl' if task.endswith('perplexity') else 'mcq'
history=collections.defaultdict(list)
done={(x['task'],x['variant']) for x in s['completed']}
for x in s['completed']:history[kind(x['task'])].append(x['elapsed_seconds'])
estimates={'gen':316.,'mcq':250.,'ppl':80.}
for k,v in history.items():estimates[k]=statistics.median(v)
tasks=json.loads((run/'samples.json').read_text())
remaining=0
for task in tasks:
    for variant in ['standard','perturbed']:
        if (task,variant) in done:continue
        estimate=estimates[kind(task)]
        if task==s.get('task') and variant in s.get('model',''):
            p=s.get('request_progress')
            elapsed=s.get('current_elapsed_seconds',0)
            if p and p['completed']/p['total']>=.1:
                fraction=p['completed']/p['total']
                estimate=max(estimate*(1-fraction),max(0,elapsed-15)*(1/fraction-1))
            else:estimate=max(0,estimate-elapsed)
        remaining+=estimate
complete=s['phase']=='stratified_tasks_complete'
if complete:remaining=0
output={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':s['phase'],'completed_runs':len(done),'total_runs':16,'completed_sample_evaluations':sum(len(tasks[t]) for t,v in done),'total_sample_evaluations':12000,'task':s.get('task'),'model':s.get('model'),'request_progress':s.get('request_progress'),'eta_minutes_range':[round(remaining*.8/60),round(remaining*1.25/60)],'eta_basis':'Median observed wall time by task type; unobserved MCQ=250s, PPL=80s. Range is heuristic, not a statistical interval. Excludes final analysis.','estimates_seconds_by_type':estimates,'live_checkpoint':'runs/mps-stratified-20/checkpoint.json','paid_gpu_used':False}
path=root/'checkpoints/007_live_progress.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(output,indent=2)+'\n');temp.replace(path)
(root/'evidence/status.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({k:output[k] for k in ['utc','phase','completed_runs','task','model','request_progress','eta_minutes_range']},ensure_ascii=False))
