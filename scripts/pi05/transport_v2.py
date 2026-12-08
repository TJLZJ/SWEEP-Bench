"""Process-local, versioned CPU-owned readback; no SDK or environment writes.

The unchanged shader and renderer synchronization remain in Camera.get_obs and
BaseEnv. No added capture/physics steps, no camera/branch fallback.
"""
from contextlib import contextmanager
import hashlib,inspect,json,textwrap
from pathlib import Path
from cpu_readback import cpu_readback,replace_method,require
from source_guard import read_lock,sha

SCHEMA='cpu_owned_to_original_render_cuda_v1'
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,sort_keys=True,indent=2,allow_nan=False)

@contextmanager
def installed(pci,output):
 import torch
 from mani_skill.utils.structs.render_camera import RenderCamera
 from mani_skill.render import SAPIEN_RENDER_SYSTEM
 lock=read_lock();target=lock['get_picture'];original=RenderCamera.get_picture
 require(Path(inspect.getsourcefile(original)).resolve()==Path(target['file']).resolve(),'Unexpected SDK method owner')
 require(sha(target['file'])==target['file_sha256'],'SDK source changed')
 require(hashlib.sha256(textwrap.dedent(inspect.getsource(original)).encode()).hexdigest()==target['function_source_sha256'],'SDK method changed')
 counts={uid:{name:0 for name in names} for uid,names in lock['expected_textures'].items()}
 order_first={};calls={uid:0 for uid in counts};error=None;device=torch.device('cuda:0')
 def read(camera,names):
  result=None
  try:
   uid=camera.name;require(uid in counts,'Unknown camera, no fallback')
   values=[names] if isinstance(names,str) else list(names)
   require(len(values)==len(counts[uid]) and set(values)==set(counts[uid]),'Texture set changed')
   config=lock['camera_identity'][uid]
   require(camera._render_cameras[0].width==config['width'] and camera._render_cameras[0].height==config['height'],'Camera dimensions changed')
   result=cpu_readback(camera,names,device=device,pci=pci,renderer_version=SAPIEN_RENDER_SYSTEM,expected_names=values)
   require(len(result)==len(values),'Incomplete texture result')
   for name,tensor in zip(values,result):
    dtype=torch.uint8 if uid=='hand_camera' and name=='Color' else torch.int16 if uid=='hand_camera' else torch.float32
    require(tensor.shape==(1,config['height'],config['width'],4) and tensor.dtype==dtype and tensor.device==device,'Raw texture representation changed')
    counts[uid][name]+=1
   if uid not in order_first:order_first[uid]=values
   require(order_first[uid]==values,'Per-process texture order changed')
   calls[uid]+=1
   return result
  finally:camera=None;names=None;result=None
 write(Path(output)/'transport-start.json',{'schema':SCHEMA,'pci':pci,'device':str(device),'expected_cameras':list(counts),'sdk_get_picture_sha256':target['function_source_sha256']})
 try:
  with replace_method(RenderCamera,'get_picture',read,original):yield
 except BaseException as exc:error=type(exc).__name__;raise
 finally:
  restored=RenderCamera.get_picture is original
  write(Path(output)/'transport-finish.json',{'schema':SCHEMA,'restored':restored,'error_type':error,'calls':calls,'textures':counts,'texture_order':order_first})
  require(restored,'Transport class method was not restored')


def validate_receipt(root,length):
 lock=read_lock();root=Path(root);start=json.loads((root/'transport-start.json').read_text());finish=json.loads((root/'transport-finish.json').read_text())
 require(start['schema']==finish['schema']==SCHEMA and start['device']=='cuda:0','Transport identity changed')
 require(finish['restored'] is True and finish['error_type'] is None,'Transport failed or not restored')
 expected=lock['expected_textures'];require(set(finish['calls'])==set(finish['textures'])==set(finish['texture_order'])==set(expected),'Camera audit incomplete')
 for uid,names in expected.items():
  require(finish['calls'][uid]==length+2,'Unexpected readback count')
  require(set(finish['textures'][uid])==set(names) and set(finish['texture_order'][uid])==set(names) and len(finish['texture_order'][uid])==len(names),'Texture audit incomplete')
  require(all(n==length+2 for n in finish['textures'][uid].values()),'Missing texture readback')
 return finish
