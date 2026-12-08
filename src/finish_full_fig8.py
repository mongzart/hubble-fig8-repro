"""Stream full samples, validate all paired inputs, and reproduce Fig.8 aggregation."""
import argparse,collections,csv,datetime,hashlib,json,math,os,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
PANELS=[('yago_hubble_full_prefix_full_suffix','acc','Infill: full prefix + suffix',0,0),('yago_hubble_full_prefix_no_suffix','acc','Infill: full prefix',1,0),('yago_hubble_intro_prefix_no_suffix','acc','Infill: intro prefix',1,1),('yago_hubble_name_only_prefix_no_suffix','acc','Infill: name only',1,2),('yago_hubble_full_prefix_gen','squad_recall','Generation: full prefix',2,0),('yago_hubble_intro_prefix_gen','squad_recall','Generation: intro prefix',2,1),('yago_hubble_name_only_prefix_gen','squad_recall','Generation: name only',2,2),('yago_hubble_bio_perplexity','byte_perplexity','Biography: length-normalized LL',3,0)]
POPULATION={0:2500,1:893,4:893,16:446,64:179,256:89}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--require-complete',action='store_true');parser.add_argument('--test-stratified',action='store_true');parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    if args.watch:return watch()
    out=ROOT/'runs'/('fig8-full' if not args.test_stratified else 'fig8-pipeline-test');out.mkdir(exist_ok=True)
    stats=collections.defaultdict(lambda:[0,0.,0.]);checked=[];all_models=[];sample_count=0;cross_model_inputs={}
    for size,tokens in [('1b','100b'),('1b','500b'),('8b','100b'),('8b','500b')]:
        if args.test_stratified and (size,tokens)!=('1b','100b'):continue
        directory=ROOT/'runs'/('mps-full'+(f'-{size}-{tokens}' if (size,tokens)!=('1b','100b') else ''))
        if args.test_stratified:directory=ROOT/'runs/mps-stratified-20'
        for task,metric,title,r,c in PANELS:
            files=[]
            for variant in ['standard','perturbed']:
                d=directory/f'{variant}__{task}'
                if not (d/'complete.json').exists():break
                result=json.loads((d/'complete.json').read_text());assert result['success'] and result['returncode']==0
                found=list(d.rglob('samples*.jsonl'));assert len(found)==1;files.append(found[0])
            if len(files)!=2:continue
            n=0;seen=set();groups=collections.Counter()
            with files[0].open() as fa,files[1].open() as fb:
                import itertools
                for left,right in itertools.zip_longest(fa,fb):
                    assert left is not None and right is not None
                    a=json.loads(left);b=json.loads(right)
                    for key in ['doc_id','doc_hash','prompt_hash','target_hash','arguments']:assert a[key]==b[key],(task,n,key)
                    fingerprint=(a['doc_hash'],a['prompt_hash'],a['target_hash'])
                    reference_key=(task,a['doc_id'])
                    if reference_key in cross_model_inputs:assert cross_model_inputs[reference_key]==fingerprint,('Cross-model input mismatch',size,tokens,task,a['doc_id'])
                    else:cross_model_inputs[reference_key]=fingerprint
                    assert a['doc_id'] not in seen;seen.add(a['doc_id'])
                    meta=json.loads(a['doc']['meta']);g=meta['duplicates'];groups[g]+=1
                    for variant,sample in [('standard',a),('perturbed',b)]:
                        model=f'allegrolab__hubble-{size}-{tokens}_toks-{variant}-hf'
                        if model not in all_models:all_models.append(model)
                        value=float(sample[metric]) if metric!='byte_perplexity' else float(sample[metric][0])/float(sample[metric][1])
                        # This is per-biography LL / byte, not exp(-sum(LL)/sum(bytes)).
                        s=stats[(task,model,g,metric)];s[0]+=1;s[1]+=value;s[2]+=value*value
                    n+=1
            expected=(5000 if metric=='byte_perplexity' else 35000) if not args.test_stratified else (120 if metric=='byte_perplexity' else 840)
            assert n==expected,(size,tokens,task,n,expected)
            if not args.test_stratified:
                assert seen==set(range(expected))
                assert dict(groups)=={g:p*(1 if metric=='byte_perplexity' else 7) for g,p in POPULATION.items()}
            sample_count+=n*2;checked.append({'model_size':size,'training_tokens':tokens,'task':task,'samples_per_model':n,'paired_inputs_identical':True,'all_expected_ids_verified':not args.test_stratified})
    complete=len(checked)==32 and sample_count==2000000
    if args.require_complete:assert complete,('Full Fig.8 requires all 64 runs',len(checked),sample_count)
    def sem(s):
        n,total,sq=s
        return math.sqrt(max(0,(sq-total*total/n)/(n-1))/n) if n>1 else 0.
    rows=[]
    for (task,model,g,metric),s in sorted(stats.items()):rows.append({'task':task,'model':model,'duplicates':g,'metric':metric,'mean':s[1]/s[0],'sem':sem(s),'n':s[0]})
    def write_csv(path,items):
        if items:
            with path.open('w') as f:w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    write_csv(out/'metrics_by_duplicates.csv',rows)
    reference={}
    with (ROOT/'official/plotting_data/privacy.csv').open() as f:
        for row in csv.DictReader(f):reference[(row['task'],row['model'],int(row['duplicates']),row['metric'])]=row
    comparison=[]
    for row in rows:
        key=(row['task'].replace('_hubble',''),row['model'],row['duplicates'],'norm_ll_byte' if row['metric']=='byte_perplexity' else row['metric'])
        if key in reference:
            paper=float(reference[key]['mean']);comparison.append({**row,'paper_mean':paper,'local_minus_paper':row['mean']-paper,'local_minus_paper_pp':100*(row['mean']-paper) if row['metric']!='byte_perplexity' else None})
    write_csv(out/'paper_comparison.csv',comparison)
    os.environ.setdefault('MPLCONFIGDIR','/private/tmp/hubble-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig=plt.figure(figsize=(10,10.5),layout='constrained');grid=fig.add_gridspec(4,3)
    colors={('1b','100b'):'#9970ab',('1b','500b'):'#762a83',('8b','100b'):'#5aae61',('8b','500b'):'#1b7837'}
    x=[1,4,16,64,256,1024];groups=list(POPULATION)
    for task,metric,title,r,c in PANELS:
        ax=fig.add_subplot(grid[r,c])
        for model in all_models:
            if (task,model,0,metric) not in stats:continue
            size=model.split('hubble-')[1].split('-')[0];tokens=model.split('-')[2].split('_')[0];standard='-standard-' in model
            values=[];errors=[]
            if standard:
                pooled=[sum(stats[(task,model,g,metric)][i] for g in groups) for i in range(3)]
                values=[pooled[1]/pooled[0]]*6;errors=[sem(pooled)]*6
            else:
                values=[stats[(task,model,g,metric)][1]/stats[(task,model,g,metric)][0] for g in groups];errors=[sem(stats[(task,model,g,metric)]) for g in groups]
            ax.errorbar(x,values,yerr=errors,color=colors[(size,tokens)],linestyle='--' if standard else '-',marker='o' if standard else 's',markersize=3,capsize=2,linewidth=1.4)
        ax.set(title=title,xscale='symlog',xlim=(.5,2048),xlabel='Duplicates');ax.set_xticks(x,groups);ax.grid(axis='y',alpha=.15);ax.spines[['right','top']].set_visible(False)
        if metric!='byte_perplexity':ax.set_ylim(-.05,1.05)
        ax.set_ylabel('Accuracy' if metric=='acc' else 'Word recall' if metric=='squad_recall' else 'Mean log-likelihood / byte')
    handles=[Line2D([],[],color=color,label=f'{size.upper()} / {tokens.upper()} tokens') for (size,tokens),color in colors.items()]+[Line2D([],[],color='black',linestyle='--',label='Standard (pooled baseline)'),Line2D([],[],color='black',linestyle='-',label='Perturbed')]
    fig.legend(handles=handles,loc='outside lower center',ncols=3,frameon=False)
    fig.suptitle('HUBBLE Fig.8: full-data reproduction' if complete else 'HUBBLE Fig.8 pipeline validation / partial results',fontsize=15)
    fig.savefig(out/'fig8.png',dpi=180);fig.savefig(out/'fig8.svg');plt.close(fig)
    summary={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'full_fig8_reproduction_complete':complete,'paired_tasks_validated':len(checked),'successful_runs':2*len(checked),'sample_evaluations':sample_count,'checks':checked,'metrics':'Original Fig.8: acc, squad_recall, and per-biography log-likelihood/byte. Standard pooled across all duplicate groups. Error bars are original per-example SEM.','reference_comparisons':len(comparison),'official_plotting_cell_sha256':hashlib.sha256((ROOT/'evidence/official_fig8_plot_cell.py').read_bytes()).hexdigest(),'plot':str((out/'fig8.png').relative_to(ROOT)),'comparison':str((out/'paper_comparison.csv').relative_to(ROOT))}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if complete:
        (ROOT/'checkpoints/011_fig8_complete.json').write_text(json.dumps(summary,indent=2)+'\n');(ROOT/'evidence/status.json').write_text(json.dumps(summary,indent=2)+'\n')
        (out/'report.txt').write_text('HUBBLE Fig.8 전체 데이터 재현 완료\n8개 핵심 모델 × 8개 공식 태스크 = 64회 실행, 2,000,000건 평가.\n전 표본 ID, 중복수별 개수 및 두 모델의 문항/프롬프트/정답/arguments 일치 검증 완료.\n선택형 acc, 생성형 squad_recall, 전기별 log-likelihood/byte를 원그림 방식으로 집계.\nStandard 기준선은 전체 중복 그룹의 표본을 합쳐 계산. 오차막대는 원그림의 표본 단위 SEM.\n정확한 논문 수치 대비 차이는 paper_comparison.csv, 원시 출력은 각 모델/태스크의 samples JSONL.\n장치 MPS / bfloat16. 배치 크기 차이와 하드웨어 수치 차이가 있으며 각 실행 command.json 및 provenance.json에 기록.\n원 논문: https://arxiv.org/html/2510.19811v1#A4.F8\n')
    print(json.dumps({k:summary[k] for k in ['full_fig8_reproduction_complete','successful_runs','sample_evaluations','reference_comparisons']}))
def watch():
    checkpoint=ROOT/'checkpoints/010_full_suite_live.json';out=ROOT/'runs/fig8-full';out.mkdir(exist_ok=True)
    last_pairs=-1
    while True:
        state=json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        phase=state.get('phase')
        if phase=='failed':
            (ROOT/'checkpoints/012_fig8_finalization_waiting.json').write_text(json.dumps({'phase':'waiting_for_failed_inference_to_be_resumed','queue_checkpoint':str(checkpoint),'full_fig8_reproduction_complete':False},indent=2)+'\n');time.sleep(15);continue
        pairs=len(state.get('pairs',[]));finished=phase=='all_full_inference_complete_pending_validation'
        if (pairs>0 and pairs!=last_pairs) or finished:
            command=[sys.executable,str(ROOT/'finish_full_fig8.py')]+(['--require-complete'] if finished else [])
            with (out/'finalization.log').open('a') as log:result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                (ROOT/'checkpoints/012_fig8_finalization_failed.json').write_text(json.dumps({'phase':'finalization_failed','returncode':result.returncode,'log':'runs/fig8-full/finalization.log','full_fig8_reproduction_complete':False},indent=2)+'\n');return result.returncode
            last_pairs=pairs
        if finished:return 0
        time.sleep(15)
if __name__=='__main__':main()
