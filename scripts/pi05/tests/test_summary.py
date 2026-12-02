import json
from pathlib import Path
import tempfile
import unittest
from summarize import aggregate,wilson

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
    def test_wilson_extremes(self):
        self.assertAlmostEqual(wilson(0,50)[0],0)
        self.assertAlmostEqual(wilson(50,50)[1],1)

if __name__=='__main__':unittest.main()
