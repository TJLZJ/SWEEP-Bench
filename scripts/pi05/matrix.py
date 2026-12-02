"""Create auditable matrix manifests; submission is a separate coordinated action."""
import argparse
import json
from pathlib import Path
from protocol import identity
from checkpoint_manifest import verify


def matrix(stage,checkpoint):
    cells=[]
    for speed in ([.25] if stage=='pilot' else [round(.10+.025*i,3) for i in range(13)]):
        for seed in ([10000] if stage=='pilot' else [10000,20000,30000]):
            for mode in ('sync','async','rtc'):
                for execute in (3,10):
                    cells.append({'checkpoint':str(Path(checkpoint).resolve()),'mode':mode,'execute':execute,
                        'seed':seed,'episodes':20 if stage=='pilot' else 50,'speed':speed,
                        'backgrounds':'table' if stage=='pilot' else 'passing'})
    return cells


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','formal'],required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cells=matrix(a.stage,a.checkpoint)
    with a.output.open('x') as f:json.dump({'stage':a.stage,'protocol':identity(),'checkpoint_id':verify(a.checkpoint,full=False)['checkpoint_id'],'cells':cells,'total_episodes':sum(x['episodes'] for x in cells)},f,indent=2)
    print(f'{len(cells)} cells, {sum(x["episodes"] for x in cells)} episodes')
