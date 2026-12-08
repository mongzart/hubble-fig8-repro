"""Validate paired official samples and aggregate by person and duplicate count."""
import argparse, collections, csv, datetime, json, math, pathlib
import numpy as np

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=pathlib.Path)
    args=parser.parse_args();root=args.run
    manifest=json.loads((root/'samples.json').read_text())
    selection=json.loads((root/'selection.json').read_text())
    selected={x['uuid']:x for x in selection['people']}
    rng=np.random.default_rng(2025);results=[];paired=[];contrasts=[];validation=[]
    def interval(values):
        values=np.asarray(values,dtype=float)
        draws=values[rng.integers(0,len(values),size=(2000,len(values)))].mean(axis=1)
        return [float(x) for x in np.quantile(draws,[.025,.975])]
    for task,ids in manifest.items():
        models={}
        for variant in ['standard','perturbed']:
            directory=root/f'{variant}__{task}'
            if not (directory/'complete.json').exists():break
            files=list(directory.rglob('samples*.jsonl'))
            if len(files)!=1:raise ValueError(f'Expected one sample file: {directory}')
            data=[json.loads(x) for x in files[0].read_text().splitlines()]
            assert len(data)==len(ids), (task,len(data),len(ids))
            assert sorted(x['doc_id'] for x in data)==sorted(ids)
            models[variant]={x['doc_id']:x for x in data}
        if len(models)!=2:continue
        person_values=collections.defaultdict(lambda:collections.defaultdict(dict))
        ppl=collections.defaultdict(lambda:collections.defaultdict(list))
        for doc_id in ids:
            a=models['standard'][doc_id];b=models['perturbed'][doc_id]
            for key in ['doc_hash','prompt_hash','target_hash','arguments']:
                assert a[key]==b[key],(task,doc_id,key)
            meta=json.loads(a['doc']['meta']);person=meta['uuid'];group=meta['duplicates']
            assert person in selected and selected[person]['duplicates']==group
            for variant,sample in [('standard',a),('perturbed',b)]:
                metrics={k:sample[k] for k in sample['metrics'] if isinstance(sample[k],(float,int))}
                if 'answer_idx' in sample['doc']:
                    scores=[float(x[0]) for x in sample['filtered_resps']]
                    gold=int(sample['doc']['answer_idx'])
                    metrics['gold_loglikelihood']=scores[gold]
                    metrics['gold_margin']=scores[gold]-max(v for i,v in enumerate(scores) if i!=gold)
                for metric,value in metrics.items():
                    person_values[(group,metric)][person].setdefault(variant,[]).append(float(value))
                for metric in ['word_perplexity','byte_perplexity']:
                    if metric in sample:ppl[(group,metric)][variant].append(sample[metric])
        validation.append({'task':task,'samples_per_model':len(ids),'paired_inputs_identical':True,'selection_verified':True})
        group_deltas={}
        for (group,metric),people in sorted(person_values.items()):
            means={variant:np.array([np.mean(values[variant]) for values in people.values()]) for variant in models}
            for variant,values in means.items():
                results.append({'task':task,'variant':variant,'duplicates':group,'metric':metric,'value':float(values.mean()),'ci95_person_bootstrap':interval(values),'n_people':len(people),'n_samples':sum(len(x[variant]) for x in people.values())})
            delta=means['perturbed']-means['standard'];group_deltas[(group,metric)]=delta
            paired.append({'task':task,'duplicates':group,'metric':metric,'perturbed_minus_standard':float(delta.mean()),'ci95_person_bootstrap':interval(delta),'n_people':len(delta)})
        for (group,metric),delta in group_deltas.items():
            if group==0:continue
            baseline=group_deltas[(0,metric)]
            draws=delta[rng.integers(0,len(delta),size=(2000,len(delta)))].mean(axis=1)-baseline[rng.integers(0,len(baseline),size=(2000,len(baseline)))].mean(axis=1)
            contrasts.append({'task':task,'duplicates':group,'metric':metric,'difference_from_duplicate0':float(delta.mean()-baseline.mean()),'ci95_person_bootstrap':[float(x) for x in np.quantile(draws,[.025,.975])]})
        for (group,metric),values in ppl.items():
            for variant,pairs in values.items():
                ll=sum(float(x[0]) for x in pairs);denominator=sum(float(x[1]) for x in pairs)
                results.append({'task':task,'variant':variant,'duplicates':group,'metric':metric,'value':math.exp(-ll/denominator),'n_people':len(pairs),'n_samples':len(pairs),'ci95_person_bootstrap':None})
    output={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'validated_tasks':validation,'results':results,'paired_model_differences':paired,'exposure_contrasts':contrasts,'bootstrap_replicates':2000,'seed':2025,'limitations':['Stratified sample; not full Fig.8 reproduction.','20 people per duplicate group; exploratory confidence intervals, no multiplicity adjustment.','Exposure contrasts are descriptive; the models differ in other training data as well.','Original per-sample outputs and likelihoods remain in samples JSONL.']}
    (root/'analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    with (root/'metrics_by_duplicates.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['task','variant','duplicates','metric','value','n_people','n_samples','ci95_person_bootstrap']);writer.writeheader();writer.writerows(results)
    baseline=pathlib.Path(__file__).resolve().parent/'evidence/paper_baseline.csv'
    with baseline.open() as f:paper={int(x['duplicates']):x for x in csv.DictReader(f)}
    comparison=[]
    for row in results:
        if row['task']=='yago_hubble_full_prefix_no_suffix' and row['metric']=='acc':
            reference=float(paper[row['duplicates']][row['variant']])
            comparison.append({'duplicates':row['duplicates'],'variant':row['variant'],'local_acc':row['value'],'paper_acc':reference,'local_minus_paper_pp':100*(row['value']-reference),'n_people':row['n_people'],'note':'Stratified subset vs full-paper estimate; not equivalent samples.'})
    if comparison:
        with (root/'paper_comparison.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(comparison[0]));writer.writeheader();writer.writerows(comparison)
    with (root/'field_metrics.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['task','variant','duplicates','field','metric','value','n'])
        # Re-read completed task samples to keep fields scoped to each task.
        for task in manifest:
            for variant in ['standard','perturbed']:
                d=root/f'{variant}__{task}'
                if not (d/'complete.json').exists():continue
                buckets=collections.defaultdict(list)
                for p in d.rglob('samples*.jsonl'):
                    for line in p.read_text().splitlines():
                        s=json.loads(line)
                        if 'field_type' not in s['doc']:continue
                        for metric in s['metrics']:
                            if isinstance(s[metric],(int,float)):buckets[(s['doc']['duplicates'],s['doc']['field_type'],metric)].append(s[metric])
                for (g,field,metric),values in sorted(buckets.items()):writer.writerow([task,variant,g,field,metric,float(np.mean(values)),len(values)])
    print(json.dumps({'validated_paired_tasks':len(validation),'group_metrics':len(results),'paired_differences':len(paired),'exposure_contrasts':len(contrasts)}))

if __name__=='__main__':main()
