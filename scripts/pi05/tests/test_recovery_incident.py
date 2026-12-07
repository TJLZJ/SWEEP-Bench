import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import recovery_incident as incident
from queue_train import atomic, read


LOG = '''Traceback (most recent call last):
  File "/repo/scripts/pi05/evaluate.py", line 146, in main
    obs,reward,terminated,truncated,info=env.step(action);step+=1
  File "/venv/mani_skill/sensors/camera.py", line 222, in get_obs
    output_textures = self.camera.get_picture(required_texture_names)
  File "/venv/mani_skill/utils/structs/render_camera.py", line 173, in get_picture
    self._render_cameras[0].get_picture_cuda(name).torch()[None, ...]
RuntimeError: vk::Device::waitForFences: ErrorDeviceLost
'''


class IncidentTests(unittest.TestCase):
    def setUp(self):
        scratch = incident.frozen.ROOT / '.tmp/recovery-incident-tests'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch);self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name);self.out = self.root / 'recovery-v1';self.out.mkdir()
        self.plan_path = self.out / 'plan.json';atomic(self.plan_path, {'frozen': 'unchanged'})
        self.matrix = self.root / 'matrix.json';atomic(self.matrix, {'cells': [{'seed': 10000}] * 22})
        self.contract = {'output': str(self.root), 'matrix': str(self.matrix)}
        self.plan = {'code': {'frozen': 'unchanged'}}
        self.result = self.root / 'evaluation/episodes/results.json'
        self.worker = self.result.parent / 'workers/episode_0036';self.worker.mkdir(parents=True)
        self.log = self.worker.with_suffix('.log');self.log.write_text(LOG)
        self.trace = [{'event': 'action', 'episode_seed': 10036, 'step': i, 'time_s': i / 20}
                      for i in range(1, 104)]
        (self.worker / 'trace.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in self.trace))
        (self.worker / 'initial-states.jsonl').write_text('{"retained":"original"}\n')
        (self.result.parent.parent / 'server.log').write_text('PI05_SERVER_READY\n')
        atomic(self.result.parent / 'progress.json', {'completed_episodes': 36, 'requested_episodes': 50})
        atomic(self.result.parent / 'failure.json', {'completed_episodes': 36, 'complete': False,
            'error': f'Worker episode 36 PID 123 failed with exit 1; see {self.log}'})
        audit = self.out / 'attempts/194482_21';audit.mkdir(parents=True)
        atomic(audit / 'started.json', {'code': self.plan['code'], 'output': str(self.result.parent.parent), 'uuid': 'GPU-test'})
        atomic(audit / 'exit.json', {'returncode': 1, 'status': 'command_failed'})
        (audit / 'resources.jsonl').write_text(json.dumps({'gpu_used_mib': 10909, 'rss': 15641202688}) + '\n')
        (self.out / 'batch-1').mkdir()
        atomic(self.out / 'batch-1/receipt.json', {'job_id': '194482', 'indices': [21, 22],
               'plan_sha256': incident.frozen.sha(self.plan_path)})
        atomic(self.out / 'state.json', {'status': 'needs_attention', 'routes': {}})
        atomic(self.out / 'stopped.json', {'error': repr(RuntimeError('Non-retryable cell 194482_21: FAILED/1:0'))})
        self.addCleanup(patch.stopall)
        patch.object(incident.frozen, 'validate_plan', return_value=(self.plan, self.contract)).start()
        patch.object(incident.frozen, 'result_path', return_value=self.result).start()
        patch.object(incident.frozen, 'accounting', return_value={21: ('FAILED', '1:0')}).start()

    def record(self):
        return incident.record(self.plan_path, '194482', 21)

    def test_real_rendering_signature_and_last_completed_step(self):
        result = incident.classify(LOG, self.trace)
        self.assertEqual(result['episode_seed'], 10036)
        self.assertEqual(result['last_completed_step'], 103)
        self.assertEqual(result['attempted_step'], 104)
        self.assertEqual(result['last_completed_sim_seconds'], 5.15)
        for invalid in ('{"success":false}', LOG.replace('ErrorDeviceLost', 'unexpected shape'),
                        LOG.replace('mani_skill/sensors/camera.py', 'policy.py'), LOG + 'some later error\n'):
            with self.assertRaises(AssertionError):
                incident.classify(invalid, self.trace)
        with self.assertRaises(AssertionError):
            incident.classify(LOG, self.trace[1:])

    def test_record_preserves_all_evidence_and_validates_hashes(self):
        stopped_bytes = (self.out / 'stopped.json').read_bytes()
        path = self.record();value = incident.validate_incident(path, self.plan_path, self.contract)
        self.assertEqual(value['diagnosis']['classification'],
                         incident.CLASSIFICATION)
        self.assertEqual(len(value['files_sha256']), 11)
        self.assertEqual((path.parent / 'stopped.original.json').read_bytes(), stopped_bytes)
        self.assertEqual((self.out / 'stopped.json').read_bytes(), stopped_bytes)
        self.log.write_text(LOG + 'changed')
        with self.assertRaisesRegex(AssertionError, 'evidence changed'):
            incident.validate_incident(path, self.plan_path, self.contract)

    def test_missing_evidence_or_wrong_attempt_cannot_be_approved(self):
        with self.assertRaisesRegex(AssertionError, 'first recovery attempts'):
            incident.record(self.plan_path, '999999', 21)
        path = self.record();value = read(path);value['files_sha256'] = {}
        path.chmod(0o644);atomic(path, value)
        with self.assertRaisesRegex(AssertionError, 'evidence inventory'):
            incident.validate_incident(path, self.plan_path, self.contract)

    def test_exact_incident_does_not_permit_other_cells_or_second_job(self):
        predicate = incident.retry_predicate(lambda c, j, i, s, e: s == 'TIMEOUT',
            [{'job_id': '194482', 'index': 21, 'slurm_state': 'FAILED', 'slurm_exit_code': '1:0'}])
        self.assertTrue(predicate({}, '194482', 21, 'FAILED', '1:0'))
        for job, index, status, code in [('194482', 22, 'FAILED', '1:0'), ('999999', 21, 'FAILED', '1:0'),
                                       ('194482', 21, 'COMPLETED', '0:0'), ('194482', 21, 'CANCELLED', '0:15')]:
            self.assertFalse(predicate({}, job, index, status, code))
        self.assertTrue(predicate({}, '999999', 21, 'TIMEOUT', '0:15'))

    def test_dispatch_preserves_stop_bytes_and_reuses_original_dispatch(self):
        path = self.record();original = incident.frozen.retryable
        def dispatch(plan):
            self.assertEqual(plan, self.plan_path)
            self.assertFalse((self.out / 'stopped.json').exists())
            self.assertTrue((path.parent / 'stopped.original.json').exists())
            self.assertTrue(incident.frozen.retryable(self.contract, '194482', 21, 'FAILED', '1:0'))
            self.assertFalse(incident.frozen.retryable(self.contract, '999999', 21, 'FAILED', '1:0'))
            atomic(self.out / 'complete.json', {'verified_by_frozen_dispatcher': True})
        with patch.dict(os.environ, {'TMUX': 'test'}), patch.object(incident.frozen, 'dispatch', side_effect=dispatch) as run:
            incident.dispatch(self.plan_path, [path]);run.assert_called_once()
        self.assertIs(incident.frozen.retryable, original)
        self.assertEqual(read(self.out / 'incident-observer.json')['incident_paths'], [str(path)])
        self.assertEqual(read(self.out / 'incident-completion.json')['complete_sha256'],
                         incident.frozen.sha(self.out / 'complete.json'))

    def test_new_unadjudicated_stop_is_never_cleared(self):
        path = self.record()
        atomic(self.out / 'stopped.json', {'error': 'another failure'})
        with patch.dict(os.environ, {'TMUX': 'test'}), patch.object(incident.frozen, 'dispatch') as run:
            with self.assertRaisesRegex(AssertionError, 'Unadjudicated stop'):
                incident.dispatch(self.plan_path, [path])
            run.assert_not_called()
        self.assertEqual(read(self.out / 'stopped.json'), {'error': 'another failure'})


if __name__ == '__main__':
    unittest.main()
