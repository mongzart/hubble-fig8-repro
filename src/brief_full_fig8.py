"""Persist a Korean ten-minute briefing while the full figure queue runs."""
import datetime,json,pathlib,time,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parent
PAIRS=[('1b','100b'),('1b','500b'),('8b','100b'),('8b','500b')]
out=ROOT/'runs/fig8-full/briefings';out.mkdir(parents=True,exist_ok=True)
last=0;last_phase=None
while True:
    now=datetime.datetime.now(datetime.timezone.utc)
    queue_path=ROOT/'checkpoints/010_full_suite_live.json'
    if not queue_path.exists():time.sleep(5);continue
    queue=json.loads(queue_path.read_text());completed=0;sample_count=0;current=None
    for size,tokens in PAIRS:
        name='mps-full'+(f'-{size}-{tokens}' if (size,tokens)!=('1b','100b') else '')
        p=ROOT/'runs'/name/'checkpoint.json'
        if not p.exists():continue
        state=json.loads(p.read_text());completed+=len(state['completed'])
        sample_count+=sum(5000 if x['task']=='yago_hubble_bio_perplexity' else 35000 for x in state['completed'])
        if state.get('phase')=='running':current={'model_size':size,'training_tokens':tokens,'task':state.get('task'),'model':state.get('model'),'requests':state.get('request_progress'),'eta_hours_range_for_current_pair':state.get('eta_hours_range'),'eta_hours_range_for_current_task':state.get('current_task_eta_hours_range'),'source_updated_utc':state.get('updated_utc')}
    final=ROOT/'checkpoints/011_fig8_complete.json'
    done=final.exists() and json.loads(final.read_text()).get('full_fig8_reproduction_complete',False)
    failed=queue.get('phase')=='failed'
    if time.monotonic()-last>=600 or done or queue.get('phase')!=last_phase:
        forecast={}
        try:
            subprocess.run([sys.executable,str(ROOT/'forecast_full_fig8.py')],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=45,check=True)
            forecast=json.loads((ROOT/'runs/fig8-full/overall_forecast.json').read_text())
        except Exception:pass
        eta={'remaining_days_central':forecast.get('overall_remaining_days_central'),'remaining_days_scenario_range':forecast.get('overall_remaining_days_scenario_range'),'forecast_as_of_kst':forecast.get('as_of_kst'),'confidence':forecast.get('confidence')}
        brief={'utc':now.isoformat(),'completed_runs':completed,'total_runs':64,'completed_sample_evaluations':sample_count,'total_sample_evaluations':2000000,'current':current,'overall_eta':'0 hours' if done else eta,'full_fig8_reproduction_complete':done,'phase':'complete' if done else queue.get('phase'),'queue_checkpoint':'checkpoints/010_full_suite_live.json','paid_gpu_used':False}
        stamp=now.strftime('%Y%m%dT%H%M%SZ');p=out/(stamp+'.json');p.write_text(json.dumps(brief,indent=2)+'\n')
        text=f'Fig.8 정기 브리핑 ({now.astimezone().isoformat()})\n완료: {completed}/64회, {sample_count:,}/2,000,000건 평가.\n현재: {current}\n전체 잔여시간: {eta}\n체크포인트: checkpoints/010_full_suite_live.json\n전체 Fig.8 완료: {done}\n'
        (out/(stamp+'.txt')).write_text(text);(ROOT/'checkpoints/013_latest_full_briefing.json').write_text(json.dumps(brief,indent=2)+'\n');print(text,flush=True);last=time.monotonic();last_phase=queue.get('phase')
    if done:break
    time.sleep(5)
