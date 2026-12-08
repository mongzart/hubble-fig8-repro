"""Scenario forecast: measured generation; explicitly assumed 8B MCQ scaling.

This is an engineering planning range, not a statistical confidence interval.
It assumes uninterrupted use of the existing Mac and current batch settings.
"""
import csv,datetime,json,pathlib,statistics,re
ROOT=pathlib.Path(__file__).resolve().parent
now=datetime.datetime.now().astimezone()
def read(name):return json.loads((ROOT/'runs'/name/'checkpoint.json').read_text())
base={'100b':read('mps-full'),'500b':read('mps-full-1b-500b')}
small=read('mps-stratified-20');batched=read('mps-stratified-20-b32')
def item(state,task,variant):return next(x for x in state['completed'] if x['task']==task and x['variant']==variant)
full_gen='yago_hubble_full_prefix_gen';full_mcq='yago_hubble_full_prefix_no_suffix'
queue=json.loads((ROOT/'checkpoints/010_full_suite_live.json').read_text())
active_path=ROOT/queue['active_checkpoint'];active=json.loads(active_path.read_text());active_tokens=queue['active_pair'].split('-')[-1];p=active['request_progress']
anchor_state=read('mps-full-8b-100b')
assert active['phase']=='running'
std_time=item(anchor_state,full_gen,'standard')['elapsed_seconds']
rate=active['measured_requests_per_second'];remaining=(p['total']-p['completed'])/rate
if active['task']==full_gen and active_tokens=='100b':
    pert_time=active['current_elapsed_seconds']+remaining
else:pert_time=item(anchor_state,full_gen,'perturbed')['elapsed_seconds']
gen_anchors={'standard':std_time,'perturbed':pert_time}
ratios=[]
for v in ['standard','perturbed']:
    a=item(small,full_mcq,v)['elapsed_seconds'];b=item(batched,full_mcq,v)['elapsed_seconds']
    ratios.append(max(1,a-15)/max(1,b-15))
batch_penalty=statistics.mean(ratios)
model_index=next((ROOT/'.hf/hub/models--allegrolab--hubble-8b-100b_toks-standard-hf').glob('snapshots/*/model.safetensors.index.json'))
big_bytes=json.loads(model_index.read_text())['metadata']['total_size']
small_bytes=next((ROOT/'.hf/hub/models--allegrolab--hubble-1b-100b_toks-standard-hf').glob('snapshots/*/model.safetensors')).stat().st_size
size_ratio=big_bytes/small_bytes
mcq_factor=size_ratio*batch_penalty
mcq_calibration=None
if p['kind']=='loglikelihood' and not active['task'].endswith('perplexity'):
    def progress_points(path):
        text=path.read_text(errors='replace')
        points=[]
        for n,total,elapsed in re.findall(r'Running loglikelihood requests:[^\r\n]*?\|\s*(\d+)/(\d+)\s*\[([^<\],]+)',text):
            if ':' not in elapsed:continue
            seconds=0
            for field in elapsed.split(':'):seconds=seconds*60+int(field)
            points.append((int(n),int(total),seconds))
        return points
    variant='standard' if '-standard-' in active['model'] else 'perturbed'
    path=f'{variant}__{active["task"]}/console.log'
    current_points=progress_points(active_path.parent/path)
    baseline_points=progress_points(ROOT/'runs/mps-full'/path)
    measured=current_points[-1]
    matched=min((x for x in baseline_points if x[2]>0),key=lambda x:abs(x[0]/x[1]-measured[0]/measured[1]))
    mcq_factor=measured[2]/matched[2]
    # Match the same progress fraction: requests are sorted by token length, so
    # early request throughput must not be naively applied to the whole task.
    remaining=(baseline_points[-1][2]-matched[2])*mcq_factor
    mcq_calibration={'task':active['task'],'variant':variant,'8b_request_count':measured[0],'8b_inference_seconds':measured[2],'matched_1b_request_count':matched[0],'matched_1b_inference_seconds':matched[2],'1b_total_inference_seconds':baseline_points[-1][2],'measured_same_progress_slowdown':mcq_factor,'method':'Match processed request fraction to completed 1B log to account for descending token-length sort.'}
rows=[]
for tokens in ['100b','500b']:
    run_name='mps-full-8b-'+tokens;path=ROOT/'runs'/run_name/'checkpoint.json'
    state=read(run_name) if path.exists() else {'completed':[]}
    done={(x['task'],x['variant']) for x in state['completed']}
    for x in base[tokens]['completed']:
        task=x['task'];variant=x['variant']
        if (task,variant) in done:continue
        if task.endswith('_gen'):
            format_ratio=item(small,task,variant)['elapsed_seconds']/item(small,full_gen,variant)['elapsed_seconds']
            corpus_ratio=item(base[tokens],task,variant)['elapsed_seconds']/item(base['100b'],task,variant)['elapsed_seconds']
            seconds=gen_anchors[variant]*format_ratio*corpus_ratio
            basis='Measured 8B full-prefix generation anchor; relative format and training-token ratios from completed 1B evaluations.'
            if tokens==active_tokens and task==active['task'] and ('-'+variant+'-') in active['model']:seconds=remaining;basis='Current 8B measured requests per second and remaining requests.'
            category='generation';low=.8;high=1.35
        elif task.endswith('perplexity'):
            seconds=x['elapsed_seconds']*size_ratio
            category='biography_ll';low=.7;high=1.5
            basis='Unmeasured 8B biography throughput; proxy is 1B full-run time times weight-size ratio. No batching penalty assumed for rolling windows.'
        else:
            seconds=x['elapsed_seconds']*mcq_factor
            category='multiple_choice';low=.5;high=1.8
            basis='8B/1B measured same-progress slowdown for the active MCQ task; extrapolated to unmeasured MCQ formats.' if mcq_calibration else 'Unmeasured 8B MCQ throughput; proxy is 1B full-run time times weight-size ratio and measured 1B batching penalty.'
            if tokens==active_tokens and task==active['task'] and ('-'+variant+'-') in active['model']:
                seconds=remaining;basis='Remaining 1B workload profile times measured 8B slowdown at the same processed-request fraction.'
        measured_anchor=next((z for z in anchor_state['completed'] if z['task']==task and z['variant']==variant),None)
        is_current=tokens==active_tokens and task==active['task'] and ('-'+variant+'-') in active['model']
        if measured_anchor and not is_current:
            corpus_ratio=item(base[tokens],task,variant)['elapsed_seconds']/item(base['100b'],task,variant)['elapsed_seconds']
            seconds=measured_anchor['elapsed_seconds']*corpus_ratio
            basis='Completed full-data 8B/100B same-task wall time, scaled by measured 1B 500B/100B same-task ratio. Assumes similar 8B throughput across checkpoints.'
            low=.7;high=1.5
        rows.append({'model_size':'8b','training_tokens':tokens,'variant':variant,'task':task,'category':category,'remaining_hours_central':seconds/3600,'remaining_hours_low_scenario':seconds*low/3600,'remaining_hours_high_scenario':seconds*high/3600,'basis':basis})
central=sum(x['remaining_hours_central'] for x in rows)+1
low=sum(x['remaining_hours_low_scenario'] for x in rows)+.5
high=sum(x['remaining_hours_high_scenario'] for x in rows)+3
by_type={k:round(sum(x['remaining_hours_central'] for x in rows if x['category']==k),1) for k in ['generation','multiple_choice','biography_ll']}
forecast={'as_of_kst':now.isoformat(),'phase':'running_full_fig8','completed_runs':64-len(rows),'remaining_runs_including_current':len(rows),'overall_remaining_hours_central':round(central,1),'overall_remaining_days_central':round(central/24,1),'overall_remaining_days_scenario_range':[round(low/24,1),round(high/24,1)],'completion_kst_central':(now+datetime.timedelta(hours=central)).isoformat(),'completion_kst_scenario_range':[(now+datetime.timedelta(hours=low)).isoformat(),(now+datetime.timedelta(hours=high)).isoformat()],'remaining_hours_by_type_central':by_type,'current_task_remaining_hours_central':round(remaining/3600,1),'confidence':'low; scenario range, not statistical confidence interval','critical_unmeasured_component':'Remaining 8B/500B formats have not run yet; same-task 8B/100B full-data measurements are used as anchors.','assumptions':['Same Mac, original bf16 models, 8B batch size 1, and current runtime.','Computer and application remain on; no new failures or extended idle periods.','Relative format effects measured in the 1B pilot transfer approximately to 8B.','Active 8B MCQ same-progress slowdown approximates the remaining MCQ formats; uncertainty is explicitly widened.'],'weight_size_ratio_measured':size_ratio,'mcq_batch_penalty_measured_on_1b':batch_penalty,'mcq_calibration':mcq_calibration,'full_fig8_reproduction_complete':False,'paid_gpu_used':False,'does_not_change_active_inference':True}
out=ROOT/'runs/fig8-full';out.mkdir(exist_ok=True)
(out/'overall_forecast.json').write_text(json.dumps(forecast,indent=2)+'\n')
with (out/'overall_forecast_tasks.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(ROOT/'checkpoints'/f'overall_forecast_{now.strftime("%Y%m%d_%H%M")}.json').write_text(json.dumps(forecast,indent=2)+'\n')
print(json.dumps(forecast,ensure_ascii=False))
