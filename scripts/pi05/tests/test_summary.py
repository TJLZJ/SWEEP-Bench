import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from summarize import aggregate,wilson
from test_pairing import fixture
from pairing import PAIRING_RULE

class SummaryTests(unittest.TestCase):
    def cell(self,mode='sync',state='same'):
        return {'config':{'task':'ConveyorAxleSeat-v0','speed':.25,'seed':10000,'inference_mode':mode,
          'replan_steps':3,'background_scope':'official_table_subset','control_frequency':20,'delay_steps':2,
          'action_horizon':10,'timing_protocol':'controlled_steps_v1','requested_episodes':2,
          'policy_identity':{'checkpoint_id':'checkpoint'}},'episodes':[
          {'episode_seed':10000,'initial_state_sha256':state,'success':True,'first_success_length':20,
           'length':25,'physical_duration_s':1.25,'end_reason':'success'},
          {'episode_seed':10001,'initial_state_sha256':'same2','success':False,'first_success_length':None,
           'length':200,'physical_duration_s':10.,'end_reason':'timeout'}]}
    def test_success_time_excludes_failures_and_uses_native_frequency(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.json';p.write_text(json.dumps(self.cell()))
            row=aggregate([p],2)['cells'][0]
            self.assertEqual(row['successful_first_seconds_mean'],1.)
            self.assertEqual(row['failure_seconds_mean'],10.)
            self.assertEqual(row['successful_first_seconds_p90'],1.)
            self.assertFalse(aggregate([p],2)['paired_initial_states_verified'])
            self.assertEqual(row['failure_timeout_count'],1)
            self.assertAlmostEqual(row['success_rate'],.5)
    def test_initial_state_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/f'{i}.json' for i in range(2)]
            for p,v in zip(paths,[self.cell(),self.cell('rtc','wrong')]):p.write_text(json.dumps(v))
            with self.assertRaises(AssertionError):aggregate(paths,2)
    def test_strict_matrix_gate_and_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for mode in ('sync','async','rtc'):
                for execute in (3,10):
                    root=Path(d)/f'{mode}{execute}';root.mkdir();(root/'videos').mkdir()
                    cell=self.cell(mode);cell['config']['replan_steps']=execute
                    cell['config']['protocol']={'protocol_id':'test'};cell['config']['policy_identity']['protocol_id']='test'
                    cell['config']['requested_episodes']=20;cell['config']['policy_identity']['checkpoint']='/checkpoint'
                    cell['episodes']=[{**cell['episodes'][0],'episode_seed':10000+i} for i in range(20)]
                    cell['config'].update(process_schema='isolated_episode_workers_v1',request_id_scope='episode_seed',worker_pids=list(range(100,120)))
                    for i,ep in enumerate(cell['episodes']):ep['worker_pid']=100+i
                    cell['config']['pairing_rule']=PAIRING_RULE
                    initial_inputs=fixture(root,cell['episodes'])
                    path=root/'results.json';path.write_text(json.dumps(cell));paths.append(path)
                    (root/'policy-stats.json').write_text(json.dumps({'errors':0,'resets':20,'checkpoint':'/checkpoint','predictions':1,'latencies_s':[.1],'initial_inputs':initial_inputs}))
                    for i in range(20):(root/'videos'/f'episode_{i:04d}.mp4').touch()
            probe=json.dumps({'streams':[{'nb_read_frames':'25','r_frame_rate':'20/1'}]})
            with patch('summarize.subprocess.check_output',return_value=probe):
                self.assertTrue(aggregate(paths,20,'pilot')['paired_initial_states_verified'])
                with self.assertRaises(AssertionError):aggregate(paths[:-1],20,'pilot')
                (paths[0].parent/'policy-stats.json').write_text(json.dumps({'errors':1,'resets':20}))
                with self.assertRaises(AssertionError):aggregate(paths,20,'pilot')
    def test_wilson_extremes(self):
        self.assertAlmostEqual(wilson(0,50)[0],0)
        self.assertAlmostEqual(wilson(50,50)[1],1)

if __name__=='__main__':unittest.main()
