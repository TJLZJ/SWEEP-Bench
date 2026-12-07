"""Linux CPU regression for the real worker-wait seam and durable recovery."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import recovery_monitor as monitor
import recover_formal as recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        scratch = monitor.ROOT / '.tmp/recovery-tests'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def env(self):
        env = dict(os.environ)
        env['SWEEP_RECOVERY_DIAGNOSTICS'] = str(self.root / 'diagnostics')
        env['PYTHONPATH'] = os.pathsep.join([str(monitor.ROOT / 'scripts/pi05/recovery_diagnostics'),
                                           str(monitor.ROOT / 'scripts/pi05')])
        return env

    def guarded(self, source, **kwargs):
        return monitor.run_guarded([sys.executable, '-c', source], self.root / 'output',
            self.root / 'diagnostics', {'signal': None}, env=self.env(),
            poll_interval=.02, grace=.15, **kwargs)

    @unittest.skipUnless(Path('/proc/self/stat').exists(), 'Linux process ownership test')
    def test_real_run_worker_stall_dumps_and_cleans_nested_sessions(self):
        """Actual evaluate_isolated parent wait plus TERM-ignoring setsid descendants."""
        grandchild = "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)"
        worker = f'''import json,os,signal,subprocess,sys,time
from pathlib import Path
signal.signal(signal.SIGTERM,signal.SIG_IGN)
p=subprocess.Popen([sys.executable,'-c',{grandchild!r}],start_new_session=True)
Path({str(self.root / 'pids.json')!r}).write_text(json.dumps([os.getpid(),p.pid]))
time.sleep(60)
'''
        driver = f'''import sys
from pathlib import Path
from evaluate_isolated import run_worker,cancellation_flag
with Path({str(self.root / 'worker.log')!r}).open('w') as log:
    run_worker([sys.executable,'-c',{worker!r}],log,cancellation_flag(),grace=.1)
'''
        start = time.monotonic()
        with self.assertRaises(monitor.Stalled):
            self.guarded(driver, startup_timeout=2, step_timeout=.2)
        self.assertLess(time.monotonic() - start, 5)
        pids = json.loads((self.root / 'pids.json').read_text())
        deadline = time.monotonic() + 2
        while any(monitor.proc_table().get(pid, {}).get('state') not in (None, 'Z') for pid in pids):
            self.assertLess(time.monotonic(), deadline, 'Nested session leaked')
            time.sleep(.02)
        stall = json.loads((self.root / 'diagnostics/stall.json').read_text())
        self.assertTrue(set(map(str, pids)).issubset(stall['processes']))
        stacks = '\n'.join(p.read_text() for p in (self.root / 'diagnostics').glob('*.stack.log'))
        self.assertIn('run_worker', stacks)
        self.assertIn('subprocess.py', stacks)

    def test_touch_is_not_progress_but_trace_growth_is(self):
        trace = self.root / 'output/episodes/workers/episode_0000/trace.jsonl'
        trace.parent.mkdir(parents=True)
        trace.write_text('one\n')
        before = monitor.progress_fingerprint(self.root / 'output')
        os.utime(trace, ns=(1, 99999999999999))
        self.assertEqual(before, monitor.progress_fingerprint(self.root / 'output'))
        with trace.open('a') as stream:
            stream.write('two\n')
        self.assertNotEqual(before, monitor.progress_fingerprint(self.root / 'output'))

    @unittest.skipUnless(Path('/proc/self/stat').exists(), 'Linux process ownership test')
    def test_loading_grace_and_real_progress(self):
        source = f'''import time
from pathlib import Path
time.sleep(2.5)
p=Path({str(self.root / 'output/episodes/workers/episode_0000/trace.jsonl')!r})
p.parent.mkdir(parents=True)
for i in range(5):
    with p.open('a') as f:f.write(str(i)+'\\n')
    time.sleep(.08)
'''
        self.assertEqual(self.guarded(source, startup_timeout=10, step_timeout=2), 0)

    @unittest.skipUnless(Path('/proc/self/stat').exists(), 'Linux process ownership test')
    def test_log_noise_does_not_mask_stall(self):
        source = f'''import time
from pathlib import Path
p=Path({str(self.root / 'server.log')!r})
while True:
    with p.open('a') as f:f.write('heartbeat\\n')
    time.sleep(.02)
'''
        with self.assertRaises(monitor.Stalled):
            self.guarded(source, startup_timeout=.2, step_timeout=.1)

    def test_fast_exit_before_process_snapshot(self):
        with patch.object(monitor, 'proc_table', return_value={}):
            self.assertEqual(self.guarded('raise SystemExit(7)', startup_timeout=1), 7)

    @unittest.skipUnless(Path('/proc/self/stat').exists(), 'Linux process ownership test')
    def test_cancellation_during_popen_returns_handle_for_cleanup(self):
        cancel = {'signal': None};children = []
        real_popen = subprocess.Popen
        def racing_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs);children.append(proc)
            cancel['signal'] = signal.SIGTERM
            return proc
        with patch.object(monitor.subprocess, 'Popen', side_effect=racing_popen):
            with self.assertRaises(InterruptedError):
                monitor.run_guarded([sys.executable, '-c', 'import time;time.sleep(60)'], self.root,
                    self.root / 'diagnostics', cancel, grace=.1)
        self.assertIsNotNone(children[0].poll())

    def test_overlay_imports_no_numerical_or_simulator_modules(self):
        source = 'import sys,json;print(json.dumps(sorted(sys.modules)))'
        modules = json.loads(subprocess.check_output([sys.executable, '-c', source], env=self.env(), text=True))
        self.assertTrue(any((self.root / 'diagnostics').glob('*.ready.json')))
        for prefix in ('numpy', 'torch', 'sweep_bench', 'ai2thor', 'gymnasium', 'random'):
            self.assertFalse(any(m == prefix or m.startswith(prefix + '.') for m in modules), prefix)

    def test_completed_routes_never_retried_even_with_zero_successes(self):
        routes = {str(i): {'successes': 0} for i in range(15)}
        self.assertEqual(recovery.pending_indices(routes), list(range(15, 234)))
        c = {'output': str(self.root)}
        self.assertFalse(recovery.retryable(c, '12', 1, 'COMPLETED', '0:0'))
        self.assertFalse(recovery.retryable(c, '12', 1, 'FAILED', '1:0'))
        self.assertFalse(recovery.retryable(c, '12', 1, 'CANCELLED', '0:15'))
        self.assertTrue(recovery.retryable(c, '12', 1, 'TIMEOUT', '0:15'))
        audit = self.root / 'recovery-v1/attempts/12_1/exit.json'
        audit.parent.mkdir(parents=True)
        audit.write_text(json.dumps({'status': 'stalled'}))
        self.assertTrue(recovery.retryable(c, '12', 1, 'FAILED', '75:0'))

    def test_durable_intent_and_receipt_prevent_duplicate_submission(self):
        plan = self.root / 'plan.json';plan.write_text('{}')
        contract = self.root / 'contract.json';contract.write_text('{}')
        with patch.object(recovery.subprocess, 'check_output', return_value='12345\n') as call:
            self.assertEqual(recovery.submit_once(plan, {'output': str(self.root)}, 1, [1, 5]), '12345')
            self.assertEqual(recovery.submit_once(plan, {'output': str(self.root)}, 1, [1, 5]), '12345')
            self.assertEqual(call.call_count, 1)
            self.assertIn('--no-requeue', call.call_args.args[0])
        with patch.object(recovery.subprocess, 'check_output', side_effect=subprocess.TimeoutExpired('sbatch', 120)) as call:
            with self.assertRaises(subprocess.TimeoutExpired):
                recovery.submit_once(plan, {'output': str(self.root)}, 2, [5])
            with self.assertRaisesRegex(AssertionError, 'Ambiguous submission'):
                recovery.submit_once(plan, {'output': str(self.root)}, 2, [5])
            self.assertEqual(call.call_count, 1)
        with self.assertRaises(AssertionError):
            recovery.submit_once(plan, {'output': str(self.root)}, 3, [5])

    def test_dispatch_retries_only_unfinished_cell_and_stops_after_second_attempt(self):
        for second_fails in (False, True):
            with self.subTest(second_fails=second_fails):
                out = self.root / str(second_fails);out.mkdir()
                plan_path = out / 'plan.json';plan_path.write_text('{}')
                plan = {'preserved_routes': {str(i): {'index': i} for i in range(15)}}
                def accounts(job):
                    if job == '101':
                        return {i: ('TIMEOUT', '0:15') if i == 15 else ('COMPLETED', '0:0')
                                for i in range(15, 234)}
                    self.assertEqual(job, '102')
                    return {15: ('TIMEOUT', '0:15') if second_fails else ('COMPLETED', '0:0')}
                with patch.dict(os.environ, {'TMUX': 'test'}), \
                     patch.object(recovery, 'validate_plan', return_value=(plan, {'output': str(out)})), \
                     patch.object(recovery, 'preserved'), \
                     patch.object(recovery, 'submit_once', side_effect=['101', '102']) as submit, \
                     patch.object(recovery, 'accounting', side_effect=accounts), \
                     patch.object(recovery, 'validate_cell', side_effect=lambda c, j, i: {'index': i, 'job_id': j}), \
                     patch.object(recovery, 'finalize') as finish, \
                     patch.object(recovery.subprocess, 'run') as cancel:
                    if second_fails:
                        with self.assertRaisesRegex(RuntimeError, 'retry budget exhausted'):
                            recovery.dispatch(plan_path)
                        self.assertTrue((out / 'stopped.json').exists())
                        finish.assert_not_called();cancel.assert_not_called()
                    else:
                        recovery.dispatch(plan_path)
                        finish.assert_called_once();cancel.assert_not_called()
                    self.assertEqual(submit.call_count, 2)
                    self.assertEqual(submit.call_args_list[0].args[2:], (1, list(range(15, 234))))
                    self.assertEqual(submit.call_args_list[1].args[2:], (2, [15]))
                    state = json.loads((out / 'state.json').read_text())
                    self.assertEqual(len(state['routes']), 233 if second_fails else 234)
                    for i in range(15):
                        self.assertEqual(state['routes'][str(i)], plan['preserved_routes'][str(i)])

    def test_monitor_signal_pauses_and_query_fault_retries_without_resubmission(self):
        for fault in ('signal', 'sacct', 'squeue'):
            with self.subTest(fault=fault):
                out = self.root / fault;out.mkdir()
                plan_path = out / 'plan.json';plan_path.write_text('{}')
                plan = {'preserved_routes': {str(i): {'index': i} for i in range(15)}}
                failed = [False]
                def command(args, **kwargs):
                    if fault == 'signal':
                        signal.raise_signal(signal.SIGTERM)
                        return '101_15|RUNNING|0:0|\n'
                    if args[0] == fault and not failed[0]:
                        failed[0] = True
                        raise subprocess.TimeoutExpired(args, 60)
                    if failed[0] and args[0] == 'sacct':
                        return ''.join(f'101_{i}|COMPLETED|0:0|\n' for i in range(15, 234))
                    if args[0] == 'squeue':
                        return '101_15\n'
                    return '101_15|RUNNING|0:0|\n'
                with patch.dict(os.environ, {'TMUX': 'test'}), \
                     patch.object(recovery, 'validate_plan', return_value=(plan, {'output': str(out)})), \
                     patch.object(recovery, 'preserved'), \
                     patch.object(recovery, 'submit_once', return_value='101') as submit, \
                     patch.object(recovery.subprocess, 'check_output', side_effect=command), \
                     patch.object(recovery, 'validate_cell', side_effect=lambda c, j, i: {'index': i}), \
                     patch.object(recovery, 'finalize') as initial_finish, \
                     patch.object(recovery.time, 'sleep'), \
                     patch.object(recovery.subprocess, 'run') as terminate:
                    recovery.dispatch(plan_path)
                    state = json.loads((out / 'state.json').read_text())
                    self.assertEqual(state['status'], 'paused' if fault == 'signal' else 'complete')
                    self.assertEqual(state['batches']['1']['job_id'], '101')
                    self.assertFalse((out / 'stopped.json').exists())
                    self.assertEqual(submit.call_count, 1);terminate.assert_not_called()
                    if fault != 'signal':
                        initial_finish.assert_called_once()
                        self.assertEqual(len(state['routes']), 234)
                        continue
                    self.assertEqual(state['routes'], plan['preserved_routes'])
                    # Restart sees the acknowledged batch; it must not submit it again.
                    with patch.object(recovery, 'accounting', return_value={i: ('COMPLETED', '0:0') for i in range(15, 234)}), \
                         patch.object(recovery, 'validate_cell', side_effect=lambda c, j, i: {'index': i}), \
                         patch.object(recovery, 'finalize') as finish:
                        recovery.dispatch(plan_path)
                        finish.assert_called_once()
                    self.assertEqual(submit.call_count, 1);terminate.assert_not_called()

    def test_query_retry_backoff_is_capped_and_signal_interrupts_wait(self):
        state = {};cancel = {'signal': None}
        operation = unittest.mock.Mock(side_effect=[recovery.AccountingUnavailable('db')] * 4 + ['ready'])
        delays = []
        def record(state, out, cancel, error, attempt):
            delays.append(min(30 * 2 ** min(attempt, 2), 120))
        with patch.object(recovery, 'accounting_delay', side_effect=record):
            self.assertEqual(recovery.query_with_retry(operation, state, self.root, cancel), 'ready')
        self.assertEqual(delays, [30, 60, 120, 120])
        def stop(_):
            cancel['signal'] = signal.SIGTERM
        with patch.object(recovery.time, 'sleep', side_effect=stop):
            with self.assertRaises(InterruptedError):
                recovery.accounting_delay(state, self.root, cancel, 'db', 4)
        self.assertEqual(json.loads((self.root / 'state.json').read_text())['status'], 'waiting_accounting')


if __name__ == '__main__':
    unittest.main()
