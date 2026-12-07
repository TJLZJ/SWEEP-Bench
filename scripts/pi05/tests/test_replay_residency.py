from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import replay_residency as d


class ResidencyTests(unittest.TestCase):
    def setUp(self):
        base = Path('.tmp/residency-tests');base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base);self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_b_starts_and_warms_server_before_worker_and_checks_after(self):
        events = []
        @contextmanager
        def server(*args):
            events.append('server_ready');yield
            events.append('idle_verified')
        def worker(*args):events.append('worker');return 0
        with mock.patch.object(d, 'resident_server', server), mock.patch.object(d, 'invoke_worker', worker):
            self.assertEqual(d.session(self.root, Path('prefix'), {}, 'B'), 0)
        self.assertEqual(events, ['server_ready', 'worker', 'idle_verified'])
        self.assertTrue(d.read(self.root / 'session.json')['server_resident'])

    def test_a_never_loads_server_and_native_worker_failure_is_not_swallowed(self):
        with mock.patch.object(d, 'resident_server') as server, mock.patch.object(d, 'invoke_worker', return_value=75):
            self.assertEqual(d.session(self.root, Path('prefix'), {}, 'A'), 75)
            server.assert_not_called()

    def test_idle_gate_rejects_prediction_or_wrong_checkpoint_or_missing_warmup(self):
        contract = {'checkpoint': str(self.root.resolve()), 'training': {'checkpoint_id': 'cid'},
                    'evaluation': {'protocol': {'protocol_id': 'pid'}}}
        info = {'checkpoint': contract['checkpoint'], 'checkpoint_id': 'cid', 'protocol_id': 'pid', 'run_id': '9'}
        stats = {'predictions': 0, 'resets': 0, 'errors': 0, 'warmup_s': {'sync': 1., 'rtc': 2.}}
        with mock.patch.dict(os.environ, SLURM_JOB_ID='9'):
            d.idle_gate(info, stats, contract)
            for change in ({'predictions': 1}, {'errors': 1}, {'resets': 1}, {'warmup_s': {'sync': 1}}):
                with self.assertRaises(AssertionError):d.idle_gate(info, {**stats, **change}, contract)
            with self.assertRaises(AssertionError):d.idle_gate({**info, 'checkpoint_id': 'other'}, stats, contract)

    def test_gpu_xml_records_graphics_and_compute_and_explicit_missing_memory(self):
        xml = '''<nvidia_smi_log><gpu><uuid>GPU-test</uuid><fb_memory_usage><used>10 MiB</used></fb_memory_usage>
        <processes><process_info><pid>1</pid><type>G</type><used_memory>N/A</used_memory></process_info>
        <process_info><pid>2</pid><type>C</type><used_memory>8 MiB</used_memory></process_info></processes></gpu></nvidia_smi_log>'''
        result = d.gpu_processes(xml)
        self.assertEqual([x['type'] for x in result['processes']], ['G', 'C'])
        self.assertEqual(result['processes'][0]['used_memory'], 'N/A')
        with self.assertRaises(AssertionError):d.gpu_processes('<nvidia_smi_log/>')

    def test_sampler_records_missing_query_without_hiding_host_and_timestamps(self):
        sample = d.ResourceSampler(self.root, 'GPU-test');self.addCleanup(sample.stream.close)
        with mock.patch.object(d.monitor, 'proc_table', return_value={}), \
             mock.patch.object(d.subprocess, 'check_output', side_effect=FileNotFoundError('unavailable')):
            sample(os.getpid())
        row = json.loads((self.root / 'process-resources.jsonl').read_text())
        self.assertIn('gpu_unavailable', row);self.assertIn('host_meminfo', row)
        self.assertLessEqual(row['monotonic_ns'], row['sample_finished']['monotonic_ns'])

    def test_residency_requires_exact_pid_uuid_compute_and_positive_memory(self):
        xml = '''<nvidia_smi_log><gpu><uuid>GPU-test</uuid><processes><process_info>
        <pid>123</pid><type>C</type><used_memory>100 MiB</used_memory>
        </process_info></processes></gpu></nvidia_smi_log>'''
        self.assertEqual(d.resident_gate(xml, 'GPU-test', 123)['process']['pid'], '123')
        for bad in (xml.replace('GPU-test', 'GPU-other'), xml.replace('<pid>123', '<pid>124'),
                    xml.replace('<type>C', '<type>G'), xml.replace('100 MiB', 'N/A'),
                    xml.replace('100 MiB', '0 MiB')):
            with self.assertRaises(AssertionError):d.resident_gate(bad, 'GPU-test', 123)

    def test_no_b_after_failed_a_and_cleanup_precedes_b(self):
        plan = self.root / 'plan.json';plan.write_text('{}')
        contract = {'evaluation': {'protocol': {'protocol_id': 'p'}}, 'training': {'checkpoint_id': 'c'}}
        for code, expected in [(75, ['A']), (0, ['A', 'B'])]:
            job = str(code)
            calls = []
            def guarded(command, output, *args, **kwargs):
                calls.append(output.name);return code
            with mock.patch.dict(os.environ, {'SLURM_JOB_ID': job, 'CUDA_VISIBLE_DEVICES': '0', 'USER': 'test'}, clear=True), \
                 mock.patch.object(d.frozen, 'sha', return_value=d.replay.PREFIX_SHA), \
                 mock.patch.object(d, 'REPLAY_SHA', d.replay.PREFIX_SHA), \
                 mock.patch.object(d.frozen, 'validate_plan', return_value=({}, contract)), \
                 mock.patch.object(d, 'read', return_value={}), \
                 mock.patch.object(d.replay, 'reconstruct'), \
                 mock.patch.object(d.subprocess, 'check_output', return_value='GPU-test\n'), \
                 mock.patch.object(d.monitor, 'run_guarded', side_effect=guarded), \
                 mock.patch.object(d, 'verify_result', return_value={'steps': 38}), \
                 mock.patch.object(d.signal, 'signal'):
                self.assertEqual(d.run(plan, d.replay.PREFIX_SHA), code)
            self.assertEqual(calls, expected)


if __name__ == '__main__':unittest.main()
