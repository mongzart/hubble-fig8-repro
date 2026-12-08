"""Run the official evaluator without the oversized optional MPS warmup buffer.

Weights, dtype, model forward, tasks and metrics are unchanged. Transformers
4.51.3 otherwise attempts one model-sized allocation before loading shards.
"""
import sys
if __name__=='__main__':
    from cuda_task_gate import wait_if_reserved
    wait_if_reserved(sys.argv)
import torch
import transformers.modeling_utils as modeling

original_warmup=modeling.caching_allocator_warmup
def compatible_warmup(model,expanded_device_map,factor=2):
    other={name:device for name,device in expanded_device_map.items() if torch.device(device).type!='mps'}
    if len(other)!=len(expanded_device_map):
        print('HUBBLE loader: skip optional single-buffer MPS allocator warmup; load original bf16 weight shards normally.',file=sys.stderr,flush=True)
    if other:return original_warmup(model,other,factor=factor)
modeling.caching_allocator_warmup=compatible_warmup

if __name__=='__main__':
    from lm_eval.models.huggingface import HFLM
    original_create=HFLM._create_model
    def measured_create(self,*args,**kwargs):
        result=original_create(self,*args,**kwargs)
        if torch.backends.mps.is_available():
            print(f'HUBBLE MPS memory after model load: tensors={torch.mps.current_allocated_memory()} driver={torch.mps.driver_allocated_memory()} recommended_max={torch.mps.recommended_max_memory()}',file=sys.stderr,flush=True)
        return result
    HFLM._create_model=measured_create
    from lm_eval.__main__ import cli_evaluate
    cli_evaluate()
