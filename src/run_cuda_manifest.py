"""Execute a prepared full-data task manifest on an existing CUDA server."""
import argparse,datetime,hashlib,json,os,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
def command(item,output):
    return [sys.executable,'-m','lm_eval','--model','hf','--model_args',f'pretrained={item["model"]},revision={item["revision"]},dtype=bfloat16','--tasks',item['task'],'--include_path',str(ROOT/'tasks'),'--device','cuda','--batch_size','auto','--max_batch_size','16','--seed','2025','--output_path',str(output),'--log_samples','--use_cache',str(output/'responses_cuda_auto16')]
def main():
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--manifest',default='manifest.json');args=p.parse_args();m=json.loads((ROOT/args.manifest).read_text())
    items=m['remaining_unstarted_tasks']
    if not args.execute:
        for item in items:
            cmd=command(item,ROOT/'results'/item['model'].replace('/','__')/item['task']);assert '--limit' not in cmd and '--samples' not in cmd
        print(json.dumps({'dry_run':True,'task_count':len(items),'held_current_local_tasks':len(m['held_current_local_task']),'samples_planned':sum(x['samples_expected'] for x in items),'device':'cuda','dtype':'bfloat16','batch':'auto, max 16','remote_started':False}));return 0
    import torch
    assert torch.cuda.is_available(),'CUDA GPU required'
    assert torch.cuda.is_bf16_supported(),'Original bf16 evaluation requires bf16 support'
    env=dict(os.environ,HF_HOME=str(ROOT/'.hf'),HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false')
    for item in items:
        out=ROOT/'results'/item['model'].replace('/','__')/item['task'];out.mkdir(parents=True,exist_ok=True)
        if (out/'complete.json').exists():continue
        cmd=command(item,out);(out/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        (out/'provenance.json').write_text(json.dumps({'item':item,'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),'manifest_sha256':hashlib.sha256((ROOT/args.manifest).read_bytes()).hexdigest(),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
        start=time.monotonic()
        with (out/'console.log').open('w') as log:result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        files=list(out.rglob('samples*.jsonl'));count=sum(sum(1 for _ in f.open()) for f in files)
        attempt={'task':item['task'],'model':item['model'],'returncode':result.returncode,'sample_count':count,'expected':item['samples_expected'],'elapsed_seconds':time.monotonic()-start,'success':result.returncode==0 and len(files)==1 and count==item['samples_expected']}
        (out/'attempt.json').write_text(json.dumps(attempt,indent=2)+'\n')
        if not attempt['success']:return 1
        (out/'complete.json').write_text(json.dumps(attempt,indent=2)+'\n');print(json.dumps(attempt),flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
