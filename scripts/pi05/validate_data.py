"""CPU acceptance: complete hashes, episode boundaries, prompts, and train-only stats."""
import argparse
import json
from pathlib import Path
import numpy as np
from prepare_data import digest
from sweep_config import SweepDataset


def main(root):
    manifest=json.loads((root/'manifest.json').read_text());task='ConveyorAxleSeat-v0'
    train,val=manifest['tasks'][task]['train'],manifest['tasks'][task]['val']
    assert len(train)==180 and len(val)==20 and not set(train)&set(val)
    for name,sha in manifest['cache_sha256'].items():assert digest(root/name)==sha
    stats=json.loads((root/task/'norm_stats.json').read_text())['norm_stats']
    ds=SweepDataset(root,task,10,'train');mask=np.isin(ds.arrays['episode'],train)
    for field,name in [('state','state'),('actions','action')]:
        values=np.asarray(ds.arrays[name][mask],dtype=np.float64)
        for key,fn in [('mean',np.mean),('std',np.std)]:np.testing.assert_allclose(stats[field][key],fn(values,axis=0))
        for key,q in [('q01',.01),('q99',.99)]:np.testing.assert_allclose(stats[field][key],np.quantile(values,q,axis=0))
    boundaries=0
    for split in ('train','val'):
        ds=SweepDataset(root,task,10,split)
        for i,index in enumerate(ds.indices):
            if index+1==ds.arrays['episode_end'][index]:
                row=ds[i];np.testing.assert_array_equal(row['actions'],np.repeat(ds.arrays['action'][index][None],10,axis=0))
                assert row['prompt']==manifest['episode_prompts'][str(int(ds.arrays['episode'][index]))]
                boundaries+=1
    assert boundaries==200
    print(json.dumps({'passed':True,'episodes':200,'frames':manifest['frames'],'boundary_checks':boundaries,
          'train':len(train),'val':len(val),'image_hashes_verified':True,'train_only_norm_verified':True}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
