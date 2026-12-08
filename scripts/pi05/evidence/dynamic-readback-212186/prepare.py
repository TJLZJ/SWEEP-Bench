"""CPU-only contract sealing; no simulator import, GPU allocation or scheduling."""
import ast,hashlib,json,textwrap
from pathlib import Path
import runner as r

def target(path,cls,method):
    text=path.read_text();tree=ast.parse(text)
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    f=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name==method)
    r.require(not f.decorator_list,'Unexpected source decorator')
    source=textwrap.dedent(''.join(text.splitlines(keepends=True)[f.lineno-1:f.end_lineno]))
    return {'file':str(path),'file_sha256':r.sha(path),'class':cls,'method':method,
            'function_source_sha256':hashlib.sha256(source.encode()).hexdigest(),'start_line':f.lineno,'end_line':f.end_lineno}

def prepare():
    candidate=r.read(r.HERE/'candidate-manifest.json');prefix=r.read(r.HERE/'prefix-manifest.json')
    sources=dict(candidate['source_files'])
    for k,v in prefix['source_files'].items():
        r.require(k not in sources or sources[k]==v,'Parent source mismatch');sources[k]=v
    artifacts=dict(candidate['original_artifacts'])
    for k,v in prefix['original_artifacts'].items():
        r.require(k not in artifacts or artifacts[k]==v,'Parent original mismatch');artifacts[k]=v
    for p,digest in {**sources,**artifacts}.items():r.require(r.sha(p)==digest,'Parent source/artifact drift: '+p)
    for file,digest in {'prefix_base.py':'4dc53cb69ed8b933456f0f64455bfc779cfa9ba11b76f3071081cd8b9f794adc','readback.py':'6549f03dcf76ca2dc49402a37c2776a8af9d5cd44e7b984db9b1c9ba35a33ca7','probe.py':'aa2e07575105cb9e6ab392c0a2c142d441c9cfbb3912449192c1cd3749c4ec85'}.items():r.require(r.sha(r.HERE/file)==digest,'Frozen dependency drift')
    packages=r.REPO/'.venv/lib/python3.12/site-packages'
    targets={'get_picture':target(packages/'mani_skill/utils/structs/render_camera.py','RenderCamera','get_picture'),
             'capture':target(packages/'mani_skill/sensors/camera.py','Camera','capture')}
    files=sorted(str(p.relative_to(r.HERE)) for p in r.HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.jsonl','.png') and '__pycache__' not in p.parts and p.name not in ('manifest.json','review.json','cpu-tests.json'))
    trace=[json.loads(x) for x in (r.HERE/'failure-211976_33/trace.jsonl').read_text().splitlines()]
    m={'schema':1,'scope':'dynamic_59_actions_full_typed_state_five_camera_rgbd','diagnostic_only':True,
        'seed':30028,'speed':.125,'steps':59,'frames_per_arm':60,'source_files':sources,'original_artifacts':artifacts,
        'bundle_files':{k:r.sha(r.HERE/k) for k in files},'versions':candidate['versions'],'formal_protocol':candidate['formal_protocol'],
        'camera_identity':candidate['camera_identity'],'expected_textures':candidate['expected_textures'],'observation_flags':candidate['observation_flags'],
        'expected_sensor_metadata':r.read(r.HERE/'expected-sensor-metadata.json'),'targets':targets,'prefix':r.base.reconstruct(trace),
        'parents':{'prefix_manifest_sha256':r.sha(r.HERE/'prefix-manifest.json'),'prefix_review_sha256':r.sha(r.HERE/'prefix-review.json'),
                   'candidate_manifest_sha256':r.sha(r.HERE/'candidate-manifest.json'),'candidate_review_sha256':r.sha(r.HERE/'candidate-review.json')},
        'original_rgb_coverage':{'known':1,'unknown':5,'full_original_history_verified':False},
        'worker_environment':r.WORKER_ENV,'physics_scope':'all get_state_dict fields, not hidden simulator solver/contact/RNG state',
        'limits':['No policy/history GPU pressure','Fixed new hash order; original hash order unknown','Extra state and RGBD CPU copies and file IO change synchronization and timing','Compatibility only, not native repair, reliability, formal evaluation or performance comparison']}
    r.write(r.HERE/'manifest.json',m);r.validate_manifest(r.HERE/'manifest.json',r.sha(r.HERE/'manifest.json'))
    print(json.dumps({'manifest_sha256':r.sha(r.HERE/'manifest.json'),'source_files':len(sources),'bundle_files':len(files),'original_artifacts':len(artifacts)},indent=2))
if __name__=='__main__':prepare()
