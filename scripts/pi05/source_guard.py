"""Fail closed if isolated entrypoints, imports, SDK bytes or runtimes drift."""
import hashlib,importlib.util,importlib.metadata,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
LOCK=ROOT/'scripts/pi05/runtime_lock.json'
def read_lock():return json.loads(LOCK.read_text())
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for data in iter(lambda:f.read(4*1024*1024),b''):h.update(data)
 return h.hexdigest()
def require(value,message):
 if not value:raise ValueError(message)
def verify_sdk():
 lock=read_lock()
 require(ROOT.resolve()!=Path(lock['original_root']).resolve(),'Original checkout cannot host candidate')
 for path,digest in lock['sdk_files'].items():require(sha(path)==digest,'SDK/native binary drift: '+path)
 require(sha(ROOT/'scripts/pi05/cpu_readback.py')==lock['transport_source_sha256'],'Reviewed owning-copy code drift')
 return {path:digest for path,digest in lock['sdk_files'].items()}
def module_origin(name):
 module=sys.modules.get(name)
 if module is not None and getattr(module,'__file__',None):return Path(module.__file__).resolve()
 spec=importlib.util.find_spec(name)
 require(spec is not None and spec.origin is not None,'Missing module: '+name)
 return Path(spec.origin).resolve()
def child_environment():
 env=dict(os.environ);env.pop("PYTHONHASHSEED",None);env["PYTHONDONTWRITEBYTECODE"]="1"
 paths=[ROOT,ROOT/"scripts/pi05",ROOT/"external/openpi/src",ROOT/"external/openpi/packages/openpi-client/src"]
 if env.get("SWEEP_RECOVERY_DIAGNOSTICS"):paths.append(ROOT/"scripts/pi05/recovery_diagnostics")
 env["PYTHONPATH"]=os.pathsep.join(map(str,paths))
 return env

def check(entry):
 lock=read_lock()
 require("PYTHONHASHSEED" not in os.environ,"Hash seed must be unset before interpreter startup")
 versions=lock["policy_versions"] if entry=="policy_server.py" else lock["sim_versions"]
 require({k:importlib.metadata.version(k) for k in versions}==versions,"Runtime package versions changed")
 require(ROOT.resolve()==Path(lock['checkout']).resolve(),'Unexpected isolated checkout')
 expected=ROOT/'scripts/pi05'/entry
 require(Path(sys.modules['__main__'].__file__).resolve()==expected.resolve(),'Unexpected entrypoint')
 expected_prefix=lock['policy_prefix'] if entry=='policy_server.py' else lock['sim_prefix']
 require(Path(sys.prefix).resolve()==Path(expected_prefix).resolve(),'Wrong Python runtime')
 origins={}
 for name in ('protocol','source_guard','cpu_readback','transport_v2','schedule','actions','rtc','pairing','render_identity','sweep_config','checkpoint_manifest'):
  actual=module_origin(name);require(actual==(ROOT/'scripts/pi05'/f'{name}.py').resolve(),'Mixed checkout import: '+name);origins[name]=str(actual)
 actual=module_origin('sweep_bench');require(actual==(ROOT/'sweep_bench/__init__.py').resolve(),'Task package came from old checkout');origins['sweep_bench']=str(actual)
 if entry=='policy_server.py':
  actual=module_origin('openpi');require(actual==(ROOT/'external/openpi/src/openpi/__init__.py').resolve(),'Wrong OpenPI checkout');origins['openpi']=str(actual)
 else:
  for name in ('mani_skill','sapien'):
   actual=module_origin(name);base=Path(lock['sim_prefix'])/'lib/python3.12/site-packages'/name
   require(actual.is_relative_to(base.resolve()),'Wrong simulator SDK origin: '+name);origins[name]=str(actual)
 return {'checkout':str(ROOT),'entrypoint':str(expected),'python_prefix':str(Path(sys.prefix).resolve()),'module_origins':origins}
