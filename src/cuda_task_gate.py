"""Reserve explicitly assigned tasks for CUDA before loading a local model."""
import json,pathlib,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
def wait_if_reserved(argv):
    claims=ROOT/'checkpoints/cuda_task_ownership.json'
    if not claims.exists() or '--output_path' not in argv:return
    out=pathlib.Path(argv[argv.index('--output_path')+1]).resolve()
    state=json.loads(claims.read_text())
    if not state.get('enabled') or str(out.relative_to(ROOT)) not in state['reserved_local_directories']:return
    print('CUDA-owned task: waiting for validated imported result; local model will not load.',flush=True)
    while True:
        state=json.loads(claims.read_text())
        if not state.get('enabled') or str(out.relative_to(ROOT)) not in state['reserved_local_directories']:return
        marker=out/'complete.json'
        if marker.exists():
            done=json.loads(marker.read_text())
            if done.get('success') and done.get('imported_from_cuda'):
                assert all((ROOT/p).is_file() for p in done['sample_files'])
                print('Validated CUDA result imported; skipping local inference.',flush=True)
                raise SystemExit(0)
        time.sleep(10)
