import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import diagnose_render as d


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        parent=Path('.tmp/diagnostic-tests');parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent);self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'phases.jsonl';self.rec=d.Recorder(self.path)
        self.addCleanup(self.rec.stream.close)

    def rows(self):return [json.loads(x) for x in self.path.read_text().splitlines()]

    def fake(self,render_error=None):
        class Env:
            def __init__(self):
                self.q=0;self.calls=[]
                pose=types.SimpleNamespace(raw_pose=[1.,2.,3.,1.,0.,0.,0.])
                self._sensors={'cam':types.SimpleNamespace(camera=types.SimpleNamespace(get_global_pose=lambda:pose))}
            def get_state_dict(self):return {'qpos':[self.q], 'actor':[0.,1.]}
            def step(self,action):
                self.calls.append(action);self.q+=1
                return self._get_obs_sensor_data()
            def _get_obs_sensor_data(self):
                if render_error:raise render_error
                return {'q':self.q}
        return Env

    def test_native_calls_return_and_action_identity_are_preserved(self):
        cls=self.fake();step,sensor=d.install_hooks(cls,self.rec,lambda x:x)
        self.addCleanup(setattr,cls,'step',step);self.addCleanup(setattr,cls,'_get_obs_sensor_data',sensor)
        env=cls();action=[.2,.3];self.assertEqual(env.step(action),{'q':1});self.assertIs(env.calls[0],action)
        rows=self.rows();phases=[x['phase'] for x in rows]
        self.assertLess(phases.index('before_physics'),phases.index('native_step_enter'))
        self.assertLess(phases.index('after_physics_before_render'),phases.index('native_render_enter'))
        self.assertLess(phases.index('native_render_exit'),phases.index('after_render'))
        readings=[x for x in rows if x['phase']=='state_read_after' and x['name'].endswith('/physics')]
        self.assertEqual([x['value']['qpos'] for x in readings],[[0],[1],[1]])
        self.assertTrue(all(x['step']==1 for x in rows))

    def test_native_error_is_not_swallowed_or_reclassified(self):
        failure=RuntimeError('native DeviceLost');cls=self.fake(failure)
        d.install_hooks(cls,self.rec,lambda x:x)
        with self.assertRaises(RuntimeError) as raised:cls().step([1])
        self.assertIs(raised.exception,failure)
        phases=[x['phase'] for x in self.rows()]
        self.assertIn('native_render_error',phases);self.assertIn('native_step_error',phases)
        self.assertNotIn('native_render_exit',phases)

    def test_state_getter_and_device_to_host_conversion_have_durable_pre_markers(self):
        seen=[]
        def getter():
            seen.append(self.rows()[-1]['phase']);return [1]
        def plain(x):
            seen.append(self.rows()[-1]['phase']);raise RuntimeError('sync failed')
        with self.assertRaisesRegex(RuntimeError,'sync failed'):self.rec.read_value('physics',getter,plain)
        self.assertEqual(seen,['state_read_before','state_read_before'])
        self.assertEqual([x['phase'] for x in self.rows()],['state_read_before','state_read_error'])

    def test_nonfinite_states_are_preserved_and_flagged_without_changing_control(self):
        result=self.rec.read_value('physics',lambda:{'q':[float('nan'),float('inf'),1]},lambda x:x)
        self.assertEqual(self.rows()[-1]['nonfinite'],['/q/0','/q/1'])
        self.assertEqual(result['q'][-1],1)

    def test_fsync_is_used_for_every_phase_record(self):
        with mock.patch.object(d.os,'fsync') as sync:
            self.rec.read_value('v',lambda:[1],lambda x:x)
        self.assertEqual(sync.call_count,2)

    def test_diagnostic_state_noise_does_not_extend_existing_watchdog(self):
        output=Path(self.temp.name)
        before=d.monitor.progress_fingerprint(output)
        self.rec.emit('state_read_before',name='new-noise')
        self.assertEqual(before,d.monitor.progress_fingerprint(output))


if __name__=='__main__':unittest.main()
