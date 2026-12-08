import datetime,json,pathlib,time,traceback,resource
import torch
r={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'torch':torch.__version__,'mps_built':torch.backends.mps.is_built(),'mps_available':torch.backends.mps.is_available(),'operations':[]}
for device in ['cpu','mps']:
 t=time.perf_counter()
 try:
  torch.manual_seed(2025)
  x=torch.randn(512,512,device=device); y=x@x
  if device=='mps':torch.mps.synchronize()
  result={'device':device,'success':True,'elapsed_seconds':time.perf_counter()-t,'shape':list(y.shape),'checksum':y.sum().item()}
  if device=='mps':result.update(allocated_bytes=torch.mps.current_allocated_memory(),driver_bytes=torch.mps.driver_allocated_memory())
 except Exception:
  result={'device':device,'success':False,'elapsed_seconds':time.perf_counter()-t,'error':traceback.format_exc()}
 r['operations'].append(result)
r['process_maxrss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
r['is_hubble_inference']=False
p=pathlib.Path('checkpoints/001_offline_torch.json');p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
