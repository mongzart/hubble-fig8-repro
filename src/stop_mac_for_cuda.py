"""Stop only verified HUBBLE local inference, preserving cached work."""
import datetime,json,os,pathlib,signal,subprocess,time,shutil
ROOT=pathlib.Path(__file__).resolve().parent
def command(pid):return subprocess.run(['ps','-o','command=','-p',str(pid)],capture_output=True,text=True).stdout.strip()
def stop():
    qp=ROOT/'checkpoints/010_full_suite_live.json';q=json.loads(qp.read_text());ap=ROOT/q['active_checkpoint'];a=json.loads(ap.read_text())
    supervisor=int(q['supervisor_pid']);child=int(a['child_pid']);sc=command(supervisor);cc=command(child)
    assert str(ROOT/'run_fig8.py') in sc and '--model-size 8b' in sc,sc
    assert str(ROOT/'eval_entry.py') in cc and str(ap.parent) in cc,cc
    parent=int(subprocess.check_output(['ps','-o','ppid=','-p',str(supervisor)],text=True));pc=command(parent)
    assert 'run_fig8.py' in pc and '--full-suite' in pc,pc
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');variant='perturbed' if '-perturbed-' in a['model'] else 'standard';d=ap.parent/(variant+'__'+a['task']);archive=d/'attempts'/('cuda_handoff_'+stamp);archive.mkdir(parents=True)
    os.kill(parent,signal.SIGTERM);os.kill(supervisor,signal.SIGTERM);os.kill(child,signal.SIGTERM)
    deadline=time.monotonic()+15
    while time.monotonic()<deadline and command(child):time.sleep(.5)
    remaining=command(child)
    if str(ROOT/'eval_entry.py') in remaining:
        os.kill(child,signal.SIGKILL);time.sleep(1)
    assert str(ROOT/'eval_entry.py') not in command(child)
    for name in ['console.log','command.json','attempt.json','process_memory.jsonl']:
        if (d/name).exists():shutil.copy2(d/name,archive/name)
    now=datetime.datetime.now(datetime.timezone.utc).isoformat();a.update(phase='awaiting_cuda_completion',updated_utc=now,local_inference_stopped=True,stop_reason='User requested remaining four tasks moved to A100; partial cache preserved.');ap.write_text(json.dumps(a,indent=2)+'\n');q.update(phase='awaiting_cuda_completion',updated_utc=now,local_inference_stopped=True);qp.write_text(json.dumps(q,indent=2)+'\n')
    record={'utc':now,'stopped_parent':parent,'stopped_supervisor':supervisor,'stopped_evaluator':child,'archive':str(archive.relative_to(ROOT)),'cache_preserved':True,'remote_started':False};(ROOT/'checkpoints/047_mac_stopped_for_a100.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record));return 0
