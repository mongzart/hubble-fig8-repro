"""Verify remote full-data samples against existing inputs before local import."""
import argparse,datetime,hashlib,itertools,json,pathlib,shutil
ROOT=pathlib.Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('results',type=pathlib.Path);args=p.parse_args()
    state=json.loads((ROOT/'checkpoints/cuda_task_ownership.json').read_text())
    for item in state['items']:
        remote=args.results/item['model'].replace('/','__')/item['task']
        if not (remote/'complete.json').exists():continue
        out=ROOT/item['local_directory']
        if (out/'complete.json').exists():continue
        done=json.loads((remote/'complete.json').read_text());assert done['success'] and done['model']==item['model'] and done['task']==item['task']
        prov=json.loads((remote/'provenance.json').read_text());assert prov['item']['revision']==item['revision']
        cmd=json.loads((remote/'command.json').read_text());assert '--limit' not in cmd and '--samples' not in cmd and cmd[cmd.index('--tasks')+1]==item['task']
        samples=list(remote.rglob('samples*.jsonl'));assert len(samples)==1
        variant='perturbed' if '-perturbed-' in item['model'] else 'standard'
        reference=next((ROOT/'runs/mps-full-8b-100b'/(variant+'__'+item['task'])).rglob('samples*.jsonl'))
        seen=set()
        with samples[0].open() as fa,reference.open() as fb:
            for a,b in itertools.zip_longest(fa,fb):
                assert a is not None and b is not None
                x,y=json.loads(a),json.loads(b)
                for key in ['doc_id','doc_hash','prompt_hash','target_hash','arguments']:assert x[key]==y[key],(item['task'],key)
                assert x['doc_id'] not in seen;seen.add(x['doc_id'])
        assert len(seen)==item['samples_expected']
        out.mkdir(parents=True,exist_ok=True);dest=out/samples[0].relative_to(remote);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(samples[0],dest)
        for name in ['command.json','provenance.json','console.log']:shutil.copy2(remote/name,out/('cuda_'+name))
        marker={'variant':variant,'task':item['task'],'elapsed_seconds':done['elapsed_seconds'],'returncode':0,'sample_files':[str(dest.relative_to(ROOT))],'success':True,'imported_from_cuda':True,'sample_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        tmp=out/'complete.importing';tmp.write_text(json.dumps(marker,indent=2)+'\n');tmp.replace(out/'complete.json');print('Imported',item['model'],item['task'],len(seen),flush=True)
if __name__=='__main__':main()
