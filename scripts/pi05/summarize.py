"""Aggregate complete cells; reject mixed checkpoints and unpaired initial states."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
from pairing import PAIRING_RULE,load_cell,compare_group


def percentile(values,q):
    values=sorted(values);position=(len(values)-1)*q;low=int(position);high=min(low+1,len(values)-1)
    return values[low]+(values[high]-values[low])*(position-low)


def wilson(successes,n):
    z=1.959963984540054;p=successes/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [mid-half,mid+half]


def aggregate(paths,expected,stage=None):
    rows=[];pairs={};identities=set();protocols=set();cells=set();checks=[];pooled={};image_pairs={};pairing_versions=set()
    for path in paths:
        value=json.loads(Path(path).read_text());c=value['config'];episodes=value['episodes']
        assert len(episodes)==expected==c['requested_episodes']
        assert c['control_frequency']==20 and c['delay_steps']==2 and c['action_horizon']==10
        assert c['timing_protocol']=='controlled_steps_v1'
        identities.add(c['policy_identity']['checkpoint_id'])
        if stage:assert c['protocol']['protocol_id']==c['policy_identity']['protocol_id']
        if stage in ('readback_pilot','readback_formal'):
            from protocol import identity
            from source_guard import ROOT,read_lock
            from transport_v2 import validate_receipt,SCHEMA
            assert c['protocol']==identity() and c['observation_transport']==SCHEMA
            assert Path(path).resolve().is_relative_to(Path(read_lock()['output_root'])/stage.removeprefix('readback_')/'evaluations'),'Old/or foreign output route'
            assert c['source_identity']['checkout']==str(ROOT)
            assert c['policy_identity']['source_identity']['checkout']==str(ROOT)
            for i,episode in enumerate(episodes):validate_receipt(Path(path).parent/'workers'/f'episode_{i:04d}',episode['length'])
        protocols.add(c.get('protocol',{}).get('protocol_id','unversioned'))
        pairing_versions.add(c.get('pairing_rule',{}).get('schema','legacy'))
        new_pairing=c.get('pairing_rule')==PAIRING_RULE
        if stage:
            assert new_pairing,'Strict acceptance requires current scene and bounded RGB protocol'
            assert c['process_schema']=='isolated_episode_workers_v1' and c['request_id_scope']=='episode_seed'
            assert len(c['worker_pids'])==len(set(c['worker_pids']))==expected
            assert [ep['worker_pid'] for ep in episodes]==c['worker_pids']
        if new_pairing:
            stats=json.loads((Path(path).parent/'policy-stats.json').read_text())
            artifacts=load_cell(path,value,stats)
            for artifact in artifacts:
                pair=(c['task'],c['speed'],c['background_scope'],artifact['seed'])
                image_pairs.setdefault(pair,[]).append((f"{c['inference_mode']}-e{c['replan_steps']}",artifact))
        key=(c['task'],c['speed'],c['seed'],c['inference_mode'],c['replan_steps'],c['background_scope'])
        assert key not in cells,'Duplicate experiment cell';cells.add(key)
        if stage:
            stats=json.loads((Path(path).parent/'policy-stats.json').read_text())
            assert stats['errors']==0 and stats['resets']==expected
            assert stats['checkpoint']==c['policy_identity']['checkpoint']
            assert stats['predictions']>0 and len(stats['latencies_s'])==stats['predictions']
            assert all(math.isfinite(x) and x>=0 for x in stats['latencies_s'])
            videos=sorted((Path(path).parent/'videos').glob('*.mp4'));assert len(videos)==expected
            for index,(ep,video) in enumerate(zip(episodes,videos)):
                assert video.name==f'episode_{index:04d}.mp4'
                probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,r_frame_rate','-of','json',str(video)],text=True))['streams'][0]
                assert int(probe['nb_read_frames'])==ep['length'] and probe['r_frame_rate']=='20/1'
            checks.append(str(path))
        assert [x['episode_seed'] for x in episodes]==list(range(c['seed'],c['seed']+expected))
        for ep in episodes:
            pair=(c['task'],c['speed'],c['background_scope'],ep['episode_seed'])
            if not new_pairing:
                old=pairs.setdefault(pair,ep['initial_state_sha256'])
                assert old==ep['initial_state_sha256'],f'Unpaired initial state: {pair}'
            assert abs(ep['physical_duration_s']-ep['length']/20)<1e-7
            if ep['success']:assert 0<ep['first_success_length']<=ep['length']
        poolkey=(c['task'],c['speed'],c['inference_mode'],c['replan_steps'],c['background_scope'])
        pooled.setdefault(poolkey,[]).extend(episodes)
        success=[x['first_success_length'] for x in episodes if x['success']]
        failures=[x for x in episodes if not x['success']]
        rows.append({'task':c['task'],'speed':c['speed'],'seed':c['seed'],'mode':c['inference_mode'],
            'execute':c['replan_steps'],'background_scope':c['background_scope'],'n':len(episodes),
            'successes':len(success),'success_rate':len(success)/len(episodes),'wilson95':wilson(len(success),len(episodes)),
            'successful_first_length_mean':statistics.mean(success) if success else None,
            'successful_first_seconds_mean':statistics.mean(success)/20 if success else None,
            'successful_first_seconds_median':statistics.median(success)/20 if success else None,
            'successful_first_seconds_p90':percentile(success,.9)/20 if success else None,
            'failure_count':len(failures),'failure_timeout_count':sum(x['end_reason']=='timeout' for x in failures),
            'failure_seconds_mean':statistics.mean(x['physical_duration_s'] for x in failures) if failures else None,
            'results_path':str(path)})
    assert len(pairing_versions)==1,'Mixed initial-state comparability protocols'
    pair_checks=[{'task':k[0],'speed':k[1],'background_scope':k[2],'seed':k[3],
        'comparisons':compare_group(v,require_six=bool(stage))} for k,v in sorted(image_pairs.items())]
    assert len(identities)==1,'Mixed checkpoint content identities'
    assert len(protocols)==1,'Mixed evaluation implementations'
    if stage:assert 'unversioned' not in protocols
    if stage:
        v2=stage in ('readback_pilot','readback_formal')
        speeds=[.4] if v2 else [.25] if stage=='pilot' else [round(.1+.025*i,3) for i in range(13)]
        seeds=([10036] if stage=='readback_pilot' else [10000,20000,30000]) if v2 else [10000] if stage=='pilot' else [10000,20000,30000]
        scope='official_table_subset' if stage=='pilot' else 'official_full_185'
        required={('ConveyorAxleSeat-v0',v,s,m,e,scope) for v in speeds for s in seeds for m in ('sync','async','rtc') for e in (3,10)}
        assert cells==required,f'Incomplete or unexpected {stage} matrix: missing={required-cells}, extra={cells-required}'
        assert expected==(6 if stage=='readback_pilot' else 20 if stage=='pilot' else 50)
    combined=[]
    for (task,speed,mode,execute,scope),eps in sorted(pooled.items()):
        successful=[x['first_success_length'] for x in eps if x['success']]
        failed=[x for x in eps if not x['success']]
        combined.append({'task':task,'speed':speed,'mode':mode,'execute':execute,'background_scope':scope,
            'n':len(eps),'successes':len(successful),'success_rate':len(successful)/len(eps),
            'wilson95':wilson(len(successful),len(eps)),
            'successful_first_length_mean':statistics.mean(successful) if successful else None,
            'successful_first_seconds_mean':statistics.mean(successful)/20 if successful else None,
            'successful_first_seconds_median':statistics.median(successful)/20 if successful else None,
            'successful_first_seconds_p90':percentile(successful,.9)/20 if successful else None,
            'failure_count':len(failed),'failure_timeout_count':sum(x['end_reason']=='timeout' for x in failed)})
    return {'pairing_rule':PAIRING_RULE if image_pairs else None,'initial_image_comparisons':pair_checks,'protocol_id':next(iter(protocols)),'combined_seed_batches':combined,'checkpoint_id':next(iter(identities)),'stage':stage,'paired_initial_states_verified':bool(stage),'artifact_checks':checks,'cells':rows}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',nargs='+',type=Path)
    p.add_argument('--expected-episodes',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=['pilot','formal','readback_pilot','readback_formal'])
    a=p.parse_args();result=aggregate(a.results,a.expected_episodes,a.stage)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    with a.output.with_suffix('.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(result['cells'][0]));writer.writeheader();writer.writerows(result['cells'])
