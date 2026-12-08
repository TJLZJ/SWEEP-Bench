"""Exercise the real strict aggregate on complete new protocol pilot artifacts."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import test_summary
from test_pairing import fixture
from pairing import PAIRING_RULE
from source_guard import ROOT,read_lock
from transport_v2 import SCHEMA
from summarize import aggregate
class Tests(unittest.TestCase):
 def test_complete_pilot_scope_and_transport_gate(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'.tmp') as d:
   paths=[];base=Path(d);lock=read_lock();lock['output_root']=d
   for mode in ('sync','async','rtc'):
    for execute in (3,10):
     root=base/'pilot/evaluations'/f'{mode}{execute}'/'episodes';root.mkdir(parents=True);(root/'videos').mkdir()
     cell=test_summary.SummaryTests().cell(mode);c=cell['config'];c.update(speed=.4,seed=10036,replan_steps=execute,protocol={'protocol_id':'new'},requested_episodes=6,background_scope='official_full_185',process_schema='isolated_episode_workers_v1',request_id_scope='episode_seed',worker_pids=list(range(100,106)),pairing_rule=PAIRING_RULE,observation_transport=SCHEMA,source_identity={'checkout':str(ROOT)})
     c['policy_identity'].update(protocol_id='new',checkpoint='/checkpoint',source_identity={'checkout':str(ROOT)})
     cell['episodes']=[{**cell['episodes'][0],'episode_seed':10036+i,'worker_pid':100+i} for i in range(6)]
     inputs=fixture(root,cell['episodes']);p=root/'results.json';p.write_text(json.dumps(cell));paths.append(p)
     (root/'policy-stats.json').write_text(json.dumps({'errors':0,'resets':6,'checkpoint':'/checkpoint','predictions':1,'latencies_s':[.1],'initial_inputs':inputs}))
     for i in range(6):
      (root/'videos'/f'episode_{i:04d}.mp4').touch();w=root/'workers'/f'episode_{i:04d}';w.mkdir(parents=True)
      names=lock['expected_textures'];(w/'transport-start.json').write_text(json.dumps({'schema':SCHEMA,'device':'cuda:0'}))
      (w/'transport-finish.json').write_text(json.dumps({'schema':SCHEMA,'restored':True,'error_type':None,'calls':{k:27 for k in names},'textures':{k:{n:27 for n in v} for k,v in names.items()},'texture_order':names}))
   probe=json.dumps({'streams':[{'nb_read_frames':'25','r_frame_rate':'20/1'}]})
   with patch('source_guard.read_lock',return_value=lock),patch('protocol.identity',return_value={'protocol_id':'new'}),patch('summarize.subprocess.check_output',return_value=probe):
    result=aggregate(paths,6,'readback_pilot');self.assertEqual(sum(x['n'] for x in result['cells']),36)
    with self.assertRaises(AssertionError):aggregate(paths[:-1],6,'readback_pilot')
    value=json.loads(paths[0].read_text());value['config']['protocol']['protocol_id']='old';paths[0].write_text(json.dumps(value))
    with self.assertRaises(AssertionError):aggregate(paths,6,'readback_pilot')
    value['config']['protocol']['protocol_id']='new';paths[0].write_text(json.dumps(value))
    receipt=paths[0].parent/'workers/episode_0000/transport-finish.json';r=json.loads(receipt.read_text());r['calls']['hand_camera']-=1;receipt.write_text(json.dumps(r))
    with self.assertRaisesRegex(ValueError,'readback count'):aggregate(paths,6,'readback_pilot')
if __name__=='__main__':unittest.main()
