"""Read the official embedded-image Parquet release into a per-task mmap cache."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

REVISION='15c180a50effe97f6a538da3e64197f936c64bab'


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):result.update(block)
    return result.hexdigest()


def split(ids):
    shuffled=np.random.default_rng(42).permutation(sorted(ids))
    count=max(1,int(np.ceil(len(ids)*.1)))
    return sorted(shuffled[count:].tolist()),sorted(shuffled[:count].tolist())


def prepare(source,output,task):
    if output.exists():raise FileExistsError(output)
    info=json.loads((source/'meta/info.json').read_text())
    assert (info['total_episodes'],info['total_frames'],info['fps'])==(16000,1259153,20)
    provenance=[json.loads(line) for line in (source/'meta/bench_episode_provenance.jsonl').read_text().splitlines()]
    selected=sorted([row for row in provenance if row['gym_id']==task],key=lambda x:x['episode_index'])
    assert len(selected)==200
    lengths={row['episode_index']:row['length'] for row in
             map(json.loads,(source/'meta/episodes.jsonl').read_text().splitlines())}
    prompts={row['task_index']:row['task'] for row in
             map(json.loads,(source/'meta/tasks.jsonl').read_text().splitlines())}
    ids=[row['episode_index'] for row in selected];n=sum(lengths[ep] for ep in ids)
    output.mkdir(parents=True)
    arrays={name:np.lib.format.open_memmap(output/f'{name}.npy',mode='w+',dtype=dtype,shape=shape)
            for name,dtype,shape in [('state',np.float32,(n,8)),('action',np.float32,(n,8)),
              ('episode',np.int64,(n,)),('episode_end',np.int64,(n,)),
              ('fixed_cam',np.uint8,(n,224,224,3)),('wrist_cam',np.uint8,(n,224,224,3))]}
    files={};ep_prompts={};offset=0
    for epinfo in selected:
        ep=epinfo['episode_index'];path=source/f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet'
        rows=pq.read_table(path).to_pylist();assert len(rows)==lengths[ep]
        assert all(r['episode_index']==ep and r['frame_index']==i for i,r in enumerate(rows))
        assert all(abs(r['timestamp']-i/20)<1e-5 for i,r in enumerate(rows))
        assert len({r['task_index'] for r in rows})==1
        prompt=prompts[rows[0]['task_index']];assert prompt==epinfo['prompt']
        ep_prompts[str(ep)]=prompt;end=offset+len(rows)
        arrays['episode'][offset:end]=ep;arrays['episode_end'][offset:end]=end
        arrays['state'][offset:end]=np.asarray([r['joint_position']+r['gripper_position'] for r in rows],dtype=np.float32)
        arrays['action'][offset:end]=np.asarray([r['actions'] for r in rows],dtype=np.float32)
        for i,row in enumerate(rows):
            for name,field in [('fixed_cam','exterior_image_1_left'),('wrist_cam','wrist_image_left')]:
                image=np.asarray(Image.open(io.BytesIO(row[field]['bytes'])).convert('RGB'))
                assert image.shape==(224,224,3)
                arrays[name][offset+i]=image
        files[str(path.relative_to(source))]=digest(path);offset=end
    assert offset==n
    for name in ('state','action'):
        assert np.isfinite(arrays[name]).all()
        assert arrays[name][:,7].min()>=-1e-5 and arrays[name][:,7].max()<=1+1e-5
    train,val=split(ids);mask=np.isin(arrays['episode'],train);stats={}
    for field,name in [('state','state'),('actions','action')]:
        values=np.asarray(arrays[name][mask],dtype=np.float64)
        stats[field]={key:fn(values,axis=0).tolist() for key,fn in [('mean',np.mean),('std',np.std)]}
        stats[field].update(q01=np.quantile(values,.01,axis=0).tolist(),q99=np.quantile(values,.99,axis=0).tolist())
    (output/task).mkdir();(output/task/'norm_stats.json').write_text(json.dumps({'norm_stats':stats},indent=2))
    for array in arrays.values():array.flush()
    for path in sorted((source/'meta').glob('*')):
        if path.is_file():files[str(path.relative_to(source))]=digest(path)
    manifest={'source':str(source),'revision':REVISION,'fps':20,'frames':n,'episodes':len(ids),
        'split_seed':42,'episode_prompts':ep_prompts,
        'tasks':{task:{'prompt':ep_prompts[str(ids[0])],'train':train,'val':val}},
        'available_official_tasks':sorted({r['gym_id'] for r in provenance}),
        'representation':'absolute_joint_targets_7_plus_open_gripper_01',
        'normalization':'train_frames_only_per_task','source_sha256':files,
        'cache_sha256':{p.name:digest(p) for p in sorted(output.glob('*.npy'))}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'complete':True,'task':task,'episodes':len(ids),'frames':n,
                      'train_episodes':len(train),'val_episodes':len(val),'train_frames':int(mask.sum())}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--task',default='ConveyorAxleSeat-v0')
    a=p.parse_args();prepare(a.source,a.output,a.task)
