"""Sequential, resumable queue for all eight core models in the original Fig.8."""
import datetime,json,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
def save(obj):
    obj['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    p=ROOT/'checkpoints/010_full_suite_live.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def main():
    existing=ROOT/'checkpoints/010_full_suite_live.json'
    if existing.exists():
        old=json.loads(existing.read_text());age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(old['updated_utc'])).total_seconds()
        if old.get('phase')=='running_full_fig8' and age<30:
            print('Full Fig.8 queue is already active; leaving it running.',flush=True);return 0
    settings=ROOT/'checkpoints/full_suite_settings.json'
    batch8=int(json.loads(settings.read_text()).get('8b_batch_size',1)) if settings.exists() else 1
    pairs=[('1b','100b',32),('1b','500b',32),('8b','100b',batch8),('8b','500b',batch8)]
    state={'phase':'running_full_fig8','total_runs':64,'expected_sample_evaluations':2000000,'full_fig8_reproduction_complete':False,'paid_gpu_used':False,'scope':'All eight original core-model curves, full YAGO validation data, original Fig.8 metrics and aggregation.','pairs':[]}
    for size,tokens,batch in pairs:
        name='mps-full'+(f'-{size}-{tokens}' if (size,tokens)!=('1b','100b') else '')
        out=ROOT/'runs'/name;p=out/'checkpoint.json'
        state.update(active_pair=f'{size}-{tokens}',active_checkpoint=str(p.relative_to(ROOT)))
        while p.exists() and json.loads(p.read_text()).get('phase')=='running':
            current=json.loads(p.read_text());state.update(active_progress=current.get('request_progress'),active_eta_hours=current.get('eta_hours_range'),active_completed_runs=len(current.get('completed',[])));save(state);time.sleep(5)
        if not p.exists() or json.loads(p.read_text()).get('phase')!='full_inference_complete_pending_validation':
            out.mkdir(parents=True,exist_ok=True)
            interpreter=ROOT/'.venv-8b/bin/python' if size=='8b' and (ROOT/'.venv-8b/bin/python').exists() else pathlib.Path(sys.executable)
            cmd=[str(interpreter),str(ROOT/'run_fig8.py'),'--device','mps','--full','--model-size',size,'--training-tokens',tokens,'--batch-size',str(batch)]
            with (out/'supervisor.log').open('a') as log:
                child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                state['supervisor_pid']=child.pid
                while child.poll() is None:
                    if p.exists():
                        current=json.loads(p.read_text());state.update(active_progress=current.get('request_progress'),active_eta_hours=current.get('eta_hours_range'),active_completed_runs=len(current.get('completed',[])))
                    save(state);time.sleep(5)
                if child.returncode!=0:
                    state.update(phase='failed',failed_pair=f'{size}-{tokens}',returncode=child.returncode);save(state);return child.returncode
        current=json.loads(p.read_text())
        assert len(current['completed'])==16 and current['phase']=='full_inference_complete_pending_validation'
        state['pairs'].append({'model_size':size,'training_tokens':tokens,'run':str(out.relative_to(ROOT)),'completed_runs':16})
        save(state)
    state.update(phase='all_full_inference_complete_pending_validation',completed_runs=64);save(state)
    return 0
if __name__=='__main__':raise SystemExit(main())
