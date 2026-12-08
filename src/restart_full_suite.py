"""Safely replace this experiment's queue and active evaluator for batch tuning."""
import datetime,json,os,pathlib,signal,subprocess,time,shutil
ROOT=pathlib.Path(__file__).resolve().parent
def restart(batch_size=8):
    qpath=ROOT/'checkpoints/010_full_suite_live.json';queue=json.loads(qpath.read_text())
    if queue.get('phase')=='failed':
        (ROOT/'checkpoints/full_suite_settings.json').write_text(json.dumps({'8b_batch_size':batch_size,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
        from run_full_suite import main
        return main()
    supervisor=int(queue['supervisor_pid'])
    command=subprocess.check_output(['ps','-o','command=','-p',str(supervisor)],text=True)
    assert str(ROOT/'run_fig8.py') in command and '--model-size 8b' in command,command
    parent=int(subprocess.check_output(['ps','-o','ppid=','-p',str(supervisor)],text=True).strip())
    parent_command=subprocess.check_output(['ps','-o','command=','-p',str(parent)],text=True)
    assert 'run_fig8.py' in parent_command and ('--full-suite' in parent_command or '--restart-suite' in parent_command),parent_command
    active=ROOT/queue['active_checkpoint'];state=json.loads(active.read_text());child=int(state['child_pid'])
    child_command=subprocess.check_output(['ps','-o','command=','-p',str(child)],text=True)
    assert str(ROOT/'eval_entry.py') in child_command and str(active.parent) in child_command,child_command
    archive=active.parent/f'{state["model"].split("-")[-2]}__{state["task"]}'/'attempts'/datetime.datetime.now(datetime.timezone.utc).strftime('batch_tuning_%Y%m%dT%H%M%SZ');archive.mkdir(parents=True)
    os.kill(parent,signal.SIGTERM)
    queue.update(phase='restarting_for_batch_tuning',updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    temp=qpath.with_suffix('.tmp');temp.write_text(json.dumps(queue,indent=2)+'\n');temp.replace(qpath)
    os.kill(child,signal.SIGTERM)
    deadline=time.monotonic()+30
    term_at=time.monotonic();forced=False
    while time.monotonic()<deadline:
        if json.loads(active.read_text()).get('phase')=='failed':break
        if not forced and time.monotonic()-term_at>10:
            current=subprocess.run(['ps','-o','command=','-p',str(child)],capture_output=True,text=True).stdout
            if str(ROOT/'eval_entry.py') in current and str(active.parent) in current:os.kill(child,signal.SIGKILL)
            forced=True
        time.sleep(1)
    else:raise RuntimeError('Old evaluator did not finish; refusing duplicate supervisors.')
    for name in ['console.log','command.json','attempt.json']:
        p=archive.parent.parent/name
        if p.exists():shutil.copy2(p,archive/name)
    assert batch_size>=1
    (ROOT/'checkpoints/full_suite_settings.json').write_text(json.dumps({'8b_batch_size':batch_size,'reason':'Original bf16 model, optional oversized warmup removed. Batch tuned from measured progress and memory pressure.','updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
    from run_full_suite import main
    return main()
