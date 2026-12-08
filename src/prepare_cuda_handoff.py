"""Prepare remaining full-data tasks for an existing CUDA server; no remote actions."""
import datetime,hashlib,json,pathlib,shutil,tarfile
ROOT=pathlib.Path(__file__).resolve().parent
now=datetime.datetime.now().astimezone();out=ROOT/'output/acceleration'/now.strftime('cuda_handoff_%Y%m%d_%H%M');out.mkdir(parents=True,exist_ok=True)
queue=json.loads((ROOT/'checkpoints/010_full_suite_live.json').read_text());active=json.loads((ROOT/queue['active_checkpoint']).read_text())
plan=json.loads((ROOT/'checkpoints/009_full_fig8_plan.json').read_text())
tasks=[];held=[];done_count=0
official=ROOT/'official/hubble-lm-eval-tasks'
import re
names=[]
for folder in ['yago_hubble_gen','yago_hubble_mcq','yago_hubble_ppl']:
    for p in sorted((official/folder).rglob('*')):
        if p.suffix not in ['.py','.yaml']:continue
        target=out/'tasks'/p.relative_to(official);target.parent.mkdir(parents=True,exist_ok=True)
        text=p.read_text()
        if p.suffix=='.yaml':
            match=re.search(r'^task:\s*(\S+)',text,re.M)
            if match:names.append(match.group(1))
            text=text.replace('dataset_kwargs:\n','dataset_kwargs:\n  revision: ead6922f114afe3a3dff468bb303f330a63e09a2\n',1)
        target.write_text(text)
for size,tokens in [('1b','100b'),('1b','500b'),('8b','100b'),('8b','500b')]:
    path=ROOT/'runs'/('mps-full'+(f'-{size}-{tokens}' if (size,tokens)!=('1b','100b') else ''))/'checkpoint.json'
    state=json.loads(path.read_text()) if path.exists() else {'completed':[]}
    done={(x['task'],x['variant']) for x in state['completed']};done_count+=len(done)
    for variant in ['standard','perturbed']:
        model=f'allegrolab/hubble-{size}-{tokens}_toks-{variant}-hf'
        for task in names:
            if (task,variant) in done:continue
            item={'model':model,'revision':plan['core_models'][model]['sha'],'task':task,'samples_expected':5000 if task.endswith('perplexity') else 35000,'local_pair_directory':str(path.parent.relative_to(ROOT))}
            if active.get('phase')=='running' and model==active['model'] and task==active['task']:held.append(item)
            else:tasks.append(item)
manifest={'created_kst':now.isoformat(),'scope':'Original Fig.8, full validation data; completed and currently running local tasks excluded.','completed_runs_preserved':done_count,'held_current_local_task':held,'remaining_unstarted_tasks':tasks,'dtype':'bfloat16','seed':2025,'harness_commit':'a7ca04353fe1ff967f6c5b631bc31a10a6943b23','dataset_revision':'ead6922f114afe3a3dff468bb303f330a63e09a2','dataset_override':'Only the dataset revision is added to copied official YAML. Prompt and metric Python code is unchanged.','remote_started':False,'paid_gpu_used':False,'safety_condition':'Refresh manifest and assign tasks before remote execution; coordinate local queue so no task runs twice. No active local process is stopped by this preparation.'}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
shutil.copy2(ROOT/'run_cuda_manifest.py',out/'run_cuda_manifest.py')
(out/'requirements-eval.txt').write_text('transformers==4.51.3\ndatasets==3.5.0\npeft==0.15.2\nlm_eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@a7ca04353fe1ff967f6c5b631bc31a10a6943b23\n')
(out/'README.txt').write_text('HUBBLE CUDA handoff - prepared, not deployed\n\nUse an existing CUDA-capable Python/PyTorch environment. Verify torch.cuda.is_available() and torch.cuda.is_bf16_supported(). Install requirements-eval.txt in an isolated environment; record its PyTorch/CUDA versions.\n\nPreview: python run_cuda_manifest.py --dry-run\nExecute only after coordinating the local queue: python run_cuda_manifest.py --execute\n\nThe runner uses original pinned HF checkpoints, bf16, official full-data YAGO tasks, seed 2025 and official harness auto batching (maximum 16). It uses a distinct CUDA response cache and per-task provenance. It does not rent a GPU, create accounts, transmit credentials, stop local processes, or copy existing local result files.\n\nThe manifest is a point-in-time snapshot: refresh it and coordinate task ownership before launch. Keep the currently running Mac task local until it finishes. Import remote results only after verifying expected IDs, sample counts and model/task/configuration against the manifest.\n')
archive=out.with_suffix('.tar.gz')
with tarfile.open(archive,'w:gz') as t:
    for p in sorted(out.rglob('*')):
        if p.is_file():t.add(p,arcname=str(out.name/p.relative_to(out)))
record={'created_kst':now.isoformat(),'completed_runs':done_count,'current_local_tasks_held':len(held),'unstarted_tasks_prepared':len(tasks),'bundle':str(archive.relative_to(ROOT)),'bundle_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'remote_started':False,'local_inference_unchanged':True,'paid_gpu_used':False}
(ROOT/'checkpoints/027_acceleration_handoff.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,ensure_ascii=False))
