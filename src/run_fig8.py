"""Resume official HUBBLE YAGO tasks, preserving YAML prompts and metrics.
Requires official/ checkout and the paper's lm-evaluation-harness installation.
"""
import argparse,datetime,hashlib,importlib.util,json,os,pathlib,re,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent

def save(path,obj):
    if isinstance(obj,dict):obj['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def read_log_tail(path, max_bytes=20000):
    """Read only the recent progress log, without rereading its full history."""
    with pathlib.Path(path).open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell()-max_bytes))
        return stream.read().decode("utf-8", errors="replace")

def main():
    if '--stop-for-cuda' in sys.argv:
        from stop_mac_for_cuda import stop
        return stop()
    if '--inspect-active' in sys.argv:
        q=json.loads((ROOT/'checkpoints/010_full_suite_live.json').read_text());p=ROOT/q['active_checkpoint'];s=json.loads(p.read_text());pid=int(s['child_pid'])
        command=subprocess.check_output(['ps','-o','command=','-p',str(pid)],text=True)
        assert str(ROOT/'eval_entry.py') in command and str(p.parent) in command
        print(subprocess.check_output(['ps','-o','pid,ppid,%cpu,rss,etime,state','-p',str(pid)],text=True),flush=True)
        target=ROOT/'evidence'/f'8b_stack_{pid}.txt';result=subprocess.run(['sample',str(pid),'1','-file',str(target)],capture_output=True,text=True)
        print(result.stdout+result.stderr,flush=True);return result.returncode
    if '--restart-briefing' in sys.argv:
        import signal,runpy
        listing=subprocess.check_output(['ps','-axo','pid=,command='],text=True)
        for row in listing.splitlines():
            parts=row.strip().split(None,1)
            if len(parts)!=2 or not parts[1].endswith('brief_full_fig8.py'):continue
            pid=int(parts[0]);cwd=subprocess.run(['lsof','-a','-p',str(pid),'-d','cwd','-Fn'],capture_output=True,text=True).stdout
            if '\nn'+str(ROOT)+'\n' in cwd:os.kill(pid,signal.SIGTERM)
        runpy.run_path(str(ROOT/'brief_full_fig8.py'),run_name='__main__');return 0
    if '--restart-suite' in sys.argv:
        from restart_full_suite import restart
        return restart(batch_size=int(sys.argv[sys.argv.index('--batch-size')+1]) if '--batch-size' in sys.argv else 8)
    a=argparse.ArgumentParser();a.add_argument('--device',choices=['mps','cpu'],default='mps');a.add_argument('--limit',type=int,default=20);a.add_argument('--stratified-persons',type=int,default=0);a.add_argument('--full',action='store_true');a.add_argument('--batch-size',type=int,default=1);a.add_argument('--tasks',default='');a.add_argument('--replace-active',action='store_true');a.add_argument('--model-size',choices=['1b','8b'],default='1b');a.add_argument('--training-tokens',choices=['100b','500b'],default='100b');a.add_argument('--full-suite',action='store_true');args=a.parse_args()
    if args.full_suite:
        from run_full_suite import main as suite_main
        return suite_main()
    revision='step48000' if args.training_tokens=='100b' else 'step238500'
    if args.batch_size<1:a.error('--batch-size must be positive')
    if args.full and args.stratified_persons:a.error('--full cannot be combined with --stratified-persons')
    out=ROOT/'runs'/(f'{args.device}-full' if args.full else f'{args.device}-stratified-{args.stratified_persons}' if args.stratified_persons else f'{args.device}-{args.limit}');out.mkdir(parents=True,exist_ok=True)
    if (args.model_size,args.training_tokens)!=('1b','100b'):
        out=out.with_name(out.name+f'-{args.model_size}-{args.training_tokens}');out.mkdir(exist_ok=True)
    if args.batch_size!=1 and not args.full:
        out=out.with_name(out.name+f'-b{args.batch_size}');out.mkdir(exist_ok=True)
    checkpoint=out/'checkpoint.json'
    if checkpoint.exists():
        previous=json.loads(checkpoint.read_text())
        pid=previous.get('child_pid')
        command=subprocess.run(['ps','-o','command=','-p',str(pid or 0)],capture_output=True,text=True).stdout
        if previous.get('phase')=='running' and ('-m lm_eval' in command or str(ROOT/'eval_entry.py') in command) and str(out) in command:
            if not args.replace_active:raise RuntimeError('This run is already active. Use --replace-active for a deliberate parameter change.')
            # Stop only this runner's verified lm_eval child; preserve its attempt evidence.
            import signal,shutil
            os.kill(pid,signal.SIGTERM)
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                if json.loads(checkpoint.read_text()).get('phase')=='failed':break
                time.sleep(1)
            else:raise RuntimeError('Previous supervisor did not finish; refusing concurrent checkpoint writes.')
            old_run=out/f'{previous["model"].split("-")[-2]}__{previous["task"]}'
            archive=old_run/'attempts'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');archive.mkdir(parents=True)
            for name in ['console.log','command.json','attempt.json','process_memory.jsonl']:
                if (old_run/name).exists():shutil.copy2(old_run/name,archive/name)
    errors=[]
    for module in ['torch','transformers','datasets','lm_eval']:
        if importlib.util.find_spec(module) is None:errors.append(f'missing dependency: {module}')
    tasks_dir=ROOT/'official/hubble-lm-eval-tasks'
    if not tasks_dir.is_dir():errors.append('missing official repository checkout')
    if args.device=='mps' and importlib.util.find_spec('torch'):
        import torch
        if not torch.backends.mps.is_available():errors.append('MPS unavailable; CPU must be selected explicitly')
    state={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':'preflight','errors':errors,'completed':[],'inference_success':False}
    save(out/'checkpoint.json',state)
    if errors:
        print(json.dumps(state,indent=2));return 2
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'official',text=True).strip()
    manifest={str(p.relative_to(tasks_dir)):hashlib.sha256(p.read_bytes()).hexdigest() for p in tasks_dir.rglob('*') if p.suffix in ['.py','.yaml']}
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    save(out/'provenance.json',{'repository_sha':sha,'official_task_sha256':manifest,'pip_freeze':freeze,'revision':'step48000','limit':args.limit,'device':args.device,'batch_size':args.batch_size,'dtype':'bfloat16' if args.device=='mps' else 'float32','seed':2025,'note':'20 is expanded attribute questions per task, not 20 people. Full Fig.8 requires full evaluation and duplicate-stratified aggregation.'})
    provenance=json.loads((out/'provenance.json').read_text());provenance.update(revision=revision,model_size=args.model_size,training_tokens=args.training_tokens);save(out/'provenance.json',provenance)
    tasks=[]
    for directory in ['yago_hubble_gen','yago_hubble_mcq','yago_hubble_ppl']:
        for p in sorted((tasks_dir/directory).glob('*.yaml')):
            m=re.search(r'^task:\s*([^\s#]+)',p.read_text(),re.M)
            if m:tasks.append(m[1])
    priority=['yago_hubble_full_prefix_gen','yago_hubble_full_prefix_no_suffix']
    tasks=sorted(set(tasks),key=lambda x:(priority.index(x) if x in priority else 99,x))
    if args.tasks:
        wanted=set(args.tasks.split(','))
        if not wanted.issubset(set(tasks)):a.error('Unknown task requested')
        tasks=[t for t in tasks if t in wanted]
    if not tasks:raise RuntimeError('No official YAGO tasks found')
    if args.full:
        provenance=json.loads((out/'provenance.json').read_text());provenance.update(limit=None,selection=None,scope='full 5000 biographies, 35000 expanded attribute questions per attribute task',note='Full-data evaluation. Fig.8 rendering must use official squad_recall and byte_perplexity metrics and original plotting aggregation.');save(out/'provenance.json',provenance)
    sample_manifest=None
    if args.stratified_persons:
        import random,collections
        from datasets import Dataset
        data_path=next((ROOT/'.hf/datasets').rglob('biographies_yago-validation.arrow'))
        data=Dataset.from_file(str(data_path));groups=collections.defaultdict(list)
        for index,doc in enumerate(data):groups[json.loads(doc['meta'])['duplicates']].append(index)
        rng=random.Random(2025);selected=[];people=[]
        for group,indices in sorted(groups.items()):
            chosen=sorted(rng.sample(indices,min(args.stratified_persons,len(indices))))
            selected.extend(chosen)
            for i in chosen:people.append({'row':i,'duplicates':group,'uuid':json.loads(data[i]['meta'])['uuid']})
        selected.sort();expanded=[i*7+j for i in selected for j in range(7)]
        sample_manifest=out/'samples.json'
        save(sample_manifest,{task:selected if task=='yago_hubble_bio_perplexity' else expanded for task in tasks})
        # Keep the CLI manifest strictly task -> indices; save() metadata is not a task.
        manifest_json=json.loads(sample_manifest.read_text());manifest_json.pop('updated_utc',None)
        sample_manifest.write_text(json.dumps(manifest_json,indent=2)+'\n')
        save(out/'selection.json',{'seed':2025,'persons_per_group':args.stratified_persons,'group_population':{str(k):len(v) for k,v in groups.items()},'people':people,'note':'Selection occurs after official full-dataset preprocessing. All seven attributes per selected person are evaluated.'})
        provenance=json.loads((out/'provenance.json').read_text());provenance.update(limit=None,selection='samples.json',selection_sha256=hashlib.sha256(sample_manifest.read_bytes()).hexdigest(),note='Stratified subset, not complete Fig.8 reproduction.');save(out/'provenance.json',provenance)
    state['total_runs']=len(tasks)*2;state['selection_manifest']=str(sample_manifest) if sample_manifest else None
    overall_start=time.monotonic();last_brief=overall_start
    for task in tasks:
        for variant in ['standard','perturbed']:
            run=out/f'{variant}__{task}';run.mkdir(exist_ok=True)
            done=run/'complete.json'
            if done.exists():
                state['completed'].append(json.loads(done.read_text()));state['inference_success']=True;continue
            model=f'allegrolab/hubble-{args.model_size}-{args.training_tokens}_toks-{variant}-hf'
            resolved_revision=revision
            plan_path=ROOT/'checkpoints/009_full_fig8_plan.json'
            if args.full and plan_path.exists():resolved_revision=json.loads(plan_path.read_text())['core_models'][model]['sha']
            dtype='bfloat16' if args.device=='mps' else 'float32'
            cmd=[sys.executable,'-m','lm_eval','--model','hf','--model_args',f'pretrained={model},revision={resolved_revision},dtype={dtype}', '--tasks',task,'--include_path',str(tasks_dir),'--device',args.device,'--batch_size',str(args.batch_size),'--limit',str(args.limit),'--seed','2025','--output_path',str(run),'--write_out','--show_config','--log_samples']
            if args.model_size=='8b' and args.device=='mps':
                cmd[1:3]=[str(ROOT/'eval_entry.py')]
                provenance=json.loads((out/'provenance.json').read_text());provenance['loader_adapter']={'path':'eval_entry.py','sha256':hashlib.sha256((ROOT/'eval_entry.py').read_bytes()).hexdigest(),'change':'Skip optional model-sized MPS warmup allocation only. Original weight shards, bf16 dtype, inference and metrics unchanged.'};save(out/'provenance.json',provenance)
            if sample_manifest:
                i=cmd.index('--limit');cmd[i:i+2]=['--samples',str(sample_manifest)]
            elif args.full:
                i=cmd.index('--limit');del cmd[i:i+2]
            if args.full:
                cache_name=f'response_cache_b{args.batch_size}'
                if args.model_size=='8b':
                    import torch
                    cache_name+='_torch'+torch.__version__.split('+')[0].replace('.','_')
                cmd.extend(['--use_cache',str(run/cache_name)])
            save(run/'command.json',cmd)
            env=dict(os.environ);env['HF_HOME']=str(ROOT/'.hf');env['TOKENIZERS_PARALLELISM']='false'
            env['HF_HUB_DISABLE_XET']='1'
            if args.full:env['HF_DATASETS_OFFLINE']='1'
            if args.model_size=='8b' and args.device=='mps':
                env['PYTORCH_MPS_HIGH_WATERMARK_RATIO']='1.0'
                env['PYTORCH_MPS_LOW_WATERMARK_RATIO']='0.9'
                provenance=json.loads((out/'provenance.json').read_text());provenance['mps_allocator_limits']={'high_watermark_ratio':1.0,'low_watermark_ratio':0.9,'basis':'Use the device recommended working set rather than oversubscribing unified memory.'};save(out/'provenance.json',provenance)
            # Never silently fall back from MPS to CPU.
            env['PYTORCH_ENABLE_MPS_FALLBACK']='0'
            state.pop('request_progress',None)
            state.update(phase='running',task=task,model=model);save(out/'checkpoint.json',state)
            start=time.monotonic()
            with (run/'console.log').open('w') as log,(run/'process_memory.jsonl').open('a') as memory:
                child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
                state['child_pid']=child.pid
                last_request_change=time.monotonic();last_request_signature=None;rate_origin=None;watchdog_term_at=None
                while child.poll() is None:
                    rss=subprocess.run(['ps','-o','rss=','-p',str(child.pid)],capture_output=True,text=True)
                    memory.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-start,'rss_kib':rss.stdout.strip() or None})+'\n');memory.flush()
                    elapsed=time.monotonic()-start
                    text=read_log_tail(log.name)
                    progress=re.findall(r'Running (generate_until|loglikelihood(?:_rolling)?) requests:[^\r\n]*?\|\s*(\d+)/(\d+)',text)
                    state.update(current_elapsed_seconds=elapsed,completed_runs=len(state['completed']),overall_elapsed_seconds=time.monotonic()-overall_start)
                    if args.stratified_persons:
                        remaining=max(0,3300*(args.stratified_persons/20)-state['overall_elapsed_seconds'])
                        state['eta_minutes_range']=[round(remaining*.7/60,1),round(remaining*1.3/60,1)]
                        state['eta_basis']='Provisional pilot extrapolation; update using observed stratified task throughput.'
                    if progress:state['request_progress']={'kind':progress[-1][0],'completed':int(progress[-1][1]),'total':int(progress[-1][2])}
                    if progress:
                        signature=(progress[-1][0],int(progress[-1][1]),int(progress[-1][2]))
                        # Rolling likelihood invokes many inner 0/1 -> 1/1 bars.
                        # Their repeated values are not an overall stalled request.
                        if task=='yago_hubble_bio_perplexity':
                            signature=signature+(pathlib.Path(log.name).stat().st_size,)
                        if signature!=last_request_signature:
                            last_request_change=time.monotonic();last_request_signature=signature
                        if signature[1]>0 and rate_origin is None:rate_origin=(signature[1],time.monotonic())
                        if args.model_size=='8b' and time.monotonic()-last_request_change>600 and signature[1]<signature[2]:
                            state['failure_reason']='No inference request progress for 600 seconds; stopping this attempt, preserving response cache.'
                            if watchdog_term_at is None:
                                print(state['failure_reason'],flush=True);child.terminate();watchdog_term_at=time.monotonic()
                            elif time.monotonic()-watchdog_term_at>15:child.kill()
                    if args.full:
                        pilot=json.loads((ROOT/'runs/mps-stratified-20/checkpoint.json').read_text())
                        estimates={(x['task'],x['variant']):max(1,x['elapsed_seconds']-15)*(5000/120)/max(1,args.batch_size**.5)+15 for x in pilot['completed']}
                        finished={(x['task'],x['variant']) for x in state['completed']}
                        remain=sum(v for k,v in estimates.items() if k not in finished and k!=(task,variant))
                        current=estimates[(task,variant)]
                        p=state.get('request_progress')
                        if p and p['completed']/p['total']>=.01:
                            f=p['completed']/p['total'];current=max(0,elapsed-15)*(1/f-1)
                        else:current=max(0,current-elapsed)
                        remain+=current
                        state.update(eta_hours_range=[round(remain*.8/3600,1),round(remain*1.3/3600,1)],eta_basis='Per-task stratified wall time scaled to full dataset, refined with current request throughput.',expected_sample_evaluations=500000,full_fig8_reproduction_complete=False)
                        if args.model_size=='8b':
                            state.update(eta_hours_range=None,eta_basis='8B whole-pair ETA not calibrated. Current-task ETA is measured separately; no 1B extrapolation is presented as an 8B ETA.')
                            if rate_origin and signature[1]-rate_origin[0]>=20 and time.monotonic()-rate_origin[1]>20:
                                rate=(signature[1]-rate_origin[0])/(time.monotonic()-rate_origin[1]);task_remaining=(signature[2]-signature[1])/rate
                                state['current_task_eta_hours_range']=[round(task_remaining*.8/3600,1),round(task_remaining*1.4/3600,1)]
                                state['measured_requests_per_second']=rate
                    save(out/'checkpoint.json',state)
                    if time.monotonic()-last_brief>=600:
                        print(f'BRIEFING {variant} {task}: {len(state["completed"])}/{len(tasks)*2} runs complete; progress={state.get("request_progress")}; log={run}',flush=True);last_brief=time.monotonic()
                        save(out/'briefing.json',state.copy());save(out/f'briefing_{datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")}.json',state.copy())
                    time.sleep(5)
            result={'variant':variant,'task':task,'elapsed_seconds':time.monotonic()-start,'returncode':child.returncode}
            samples=list(run.rglob('*samples*.jsonl'))
            result['sample_files']=[str(p.relative_to(ROOT)) for p in samples]
            result['success']=child.returncode==0 and any(p.stat().st_size>0 for p in samples)
            save(run/'attempt.json',result)
            if not result['success']:
                state.update(phase='failed',last_attempt=result);save(out/'checkpoint.json',state);return 1
            save(done,result);state['completed'].append(result);state['inference_success']=True;save(out/'checkpoint.json',state)
            print(json.dumps(result),flush=True)
    state['phase']='full_inference_complete_pending_validation' if args.full else 'stratified_tasks_complete' if args.stratified_persons else 'pilot_tasks_complete';state.update(remaining_seconds=0,eta_minutes_range=[0,0],completed_runs=len(state['completed']));save(out/'checkpoint.json',state);return 0

if __name__=='__main__':raise SystemExit(main())
