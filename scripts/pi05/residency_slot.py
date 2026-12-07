"""Durable one-episode diagnostic placement without exceeding four SWEEP GPUs."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

import recover_formal as frozen
import recovery_placement as placement
from queue_train import atomic, read, try_lock

SLOT_WAIT_SECONDS = 900
PENDING_WAIT_SECONDS = 600
PLACEMENT = {'partition': 'gpu', 'exclude_nodes': ['node2', 'node3', 'node4'], 'eligible_nodes': ['node5']}
# Exact controller validation errors only. The generic sbatch failure prefix also
# appears after communication timeouts where a job may already have been accepted.
DEFINITIVE_REJECTIONS = {
    'sbatch: error: Batch job submission failed: Invalid partition name specified',
    'sbatch: error: Batch job submission failed: Invalid account or account/partition combination specified',
}


def partition_snapshot():
    raw = subprocess.check_output(['sinfo', '-p', 'gpu', '-N', '-h', '-o', '%N'], text=True, timeout=30)
    assert sorted(set(raw.split())) == ['node2', 'node3', 'node4', 'node5'], 'Partition membership changed'
    return raw


def restore(state_path, state, array, outcome):
    state.update(status='restore_intent', outcome=outcome,
                 restore_command=['scontrol', 'update', f'JobId={array}', 'ArrayTaskThrottle=4'])
    atomic(state_path, state)
    after = update_throttle(state_path.parent, array, 4, state['restore_command'])
    state.update(status='restored', after=after, finished_at=time.time());atomic(state_path, state)


def update_throttle(out, array, target, command):
    """scontrol may report finished array elements although the shared limit changed."""
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
        operation = {'returncode': 0}
    except subprocess.CalledProcessError as exc:
        operation = {'returncode': exc.returncode, 'stdout': exc.stdout, 'stderr': exc.stderr}
    except subprocess.TimeoutExpired as exc:
        operation = {'error': repr(exc)}
    atomic(out / f'throttle-{target}-operation.json', {**operation, 'command': command, 'time': time.time()})
    observed = throttle(array, target)  # All extant records, correct owner/array; fail closed if not verified.
    atomic(out / f'throttle-{target}-readback.json', {'raw': observed, 'time': time.time()})
    return observed


def throttle(job, expected):
    raw = subprocess.check_output(['scontrol', '-o', 'show', 'job', job], text=True, timeout=30)
    rows = [dict(re.findall(r'(\S+?)=(\S*)', x)) for x in raw.strip().splitlines()]
    assert rows and all(x['ArrayJobId'] == job and x['UserId'].endswith(f'({os.getuid()})') for x in rows)
    assert all(x['ArrayTaskThrottle'] == str(expected) for x in rows)
    return raw


def allocation_rows(job):
    raw = subprocess.check_output(['squeue', '--array', '--noheader', '-j', job, '-o', '%i|%T|%N'],
                                  text=True, timeout=30)
    rows = [x.strip().split('|') for x in raw.splitlines()]
    assert all(len(x) == 3 and re.fullmatch(re.escape(job) + r'_\d+', x[0]) for x in rows)
    return rows


def active_count(rows):
    return sum(state not in ('PENDING', 'COMPLETED', 'CANCELLED', 'FAILED', 'TIMEOUT', 'NODE_FAIL')
               or bool(node and node != '(null)') for _, state, node in rows)


def run(plan_path):
    assert os.environ.get('TMUX')
    frozen.validate_plan(plan_path)
    receipt = read(plan_path.parent / 'batch-1/receipt.json');array = receipt['job_id']
    assert array == '194482'
    out = plan_path.parent / 'diagnostic-residency-ab';out.mkdir(exist_ok=True)
    with try_lock(out / 'capacity.lock') as lock:
        assert lock is not None
        state_path = out / 'capacity.json'
        if state_path.exists():
            state = read(state_path)
            assert state['plan_sha256'] == frozen.sha(plan_path)
            assert state['source_sha256'] == frozen.sha(Path(__file__))
            assert state['placement'] == PLACEMENT
            if state['status'] == 'restored':return
        else:
            state = {'status': 'created', 'plan_sha256': frozen.sha(plan_path),
                     'source_sha256': frozen.sha(Path(__file__)), 'array_job_id': array,
                     'placement': PLACEMENT, 'partition_snapshot': partition_snapshot(),
                     'diagnostic_source_sha256': frozen.sha(placement.frozen.ROOT / 'scripts/pi05/replay_residency.py'),
                     'before': throttle(array, 4), 'time': time.time()}
            atomic(state_path, state)
        if state['status'] == 'created':
            command = ['scontrol', 'update', f'JobId={array}', 'ArrayTaskThrottle=3']
            state.update(status='throttle_intent', command=command);atomic(state_path, state)
            after = update_throttle(out, array, 3, command)
            state.update(status='waiting_slot', throttle_after=after);atomic(state_path, state)
        assert state['status'] != 'throttle_intent', 'Reconcile uncertain throttle update before restart'
        if state['status'] == 'restore_intent' and 'diagnostic_job_id' not in state:
            assert not (out / 'submission-intent.json').exists() or state['outcome'] == 'submission_rejected'
            restore(state_path, state, array, state['outcome']);return
        while 'diagnostic_job_id' not in state:
            assert not (out / 'submission-intent.json').exists(), 'Unknown diagnostic receipt; never submit twice'
            if time.time() - state['time'] > SLOT_WAIT_SECONDS:
                restore(state_path, state, array, 'not_run_no_slot_within_900_seconds');return
            try:
                throttle(array, 3);rows = allocation_rows(array)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                time.sleep(30);continue
            atomic(out / 'allocation-check.json', {'rows': rows, 'active': active_count(rows), 'time': time.time()})
            if active_count(rows) > 3:
                time.sleep(15);continue
            source = placement.frozen.ROOT / 'scripts/pi05/replay_residency.py'
            assert frozen.sha(source) == state['diagnostic_source_sha256']
            command = ['sbatch', '--parsable', '--partition=gpu', '--exclude=node2,node3,node4', '--gres=gpu:1', '--cpus-per-task=8',
                       '--mem=64G', '--time=00:40:00', '--no-requeue', '--job-name=sweep-diag-residency',
                       '--comment=sweep-residency-diagnostic-' + frozen.sha(plan_path)[:16],
                       '--output=/shared/public/%u/SWEEP-Bench/logs/%x-%j.log',
                       '--wrap', shlex.join([str(placement.frozen.ROOT / '.venv/bin/python'), str(source),
                                             'run', '--plan', str(plan_path), '--source-sha256', frozen.sha(source)])]
            atomic(out / 'submission-intent.json', {'command': command, 'allocation_rows': rows,
                   'placement': PLACEMENT, 'partition_snapshot': partition_snapshot(),
                   'plan_sha256': frozen.sha(plan_path), 'diagnostic_source_sha256': frozen.sha(source), 'time': time.time()})
            try:
                job = subprocess.check_output(command, text=True, stderr=subprocess.PIPE, timeout=120).strip().split(';')[0]
            except subprocess.CalledProcessError as exc:
                # Only a definitive controller rejection establishes no job was accepted.
                if (exc.stderr or '').strip() not in DEFINITIVE_REJECTIONS:
                    raise
                state['submission_error'] = {'returncode': exc.returncode, 'stderr': exc.stderr}
                restore(state_path, state, array, 'submission_rejected');return
            assert job.isdecimal()
            state.update(status='diagnostic_submitted', diagnostic_job_id=job, submitted_at=time.time());atomic(state_path, state)
            atomic(out / 'submission-receipt.json', {'job_id': job, 'placement': PLACEMENT, 'command': command,
                   'diagnostic_source_sha256': frozen.sha(source), 'source_sha256': frozen.sha(Path(__file__)), 'time': time.time()})
        job = state['diagnostic_job_id']
        while True:
            try:
                queue = subprocess.check_output(['squeue', '--noheader', '-j', job, '-o', '%i|%T|%N'], text=True, timeout=30)
                account = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode'], text=True, timeout=30)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                time.sleep(30);continue
            rows = [x.strip().split('|') for x in account.splitlines() if x.strip()]
            terminal = [x for x in rows if x[0] == job and x[1].split()[0] in
                        ('COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'NODE_FAIL', 'BOOT_FAIL', 'OUT_OF_MEMORY', 'PREEMPTED')]
            if not queue.strip() and terminal:
                state['diagnostic_accounting'] = terminal
                restore(state_path, state, array, 'diagnostic_terminal');return
            queued = [x.strip().split('|') for x in queue.splitlines() if x.strip()]
            if time.time() - state['submitted_at'] > PENDING_WAIT_SECONDS and queued and all(x[1] == 'PENDING' for x in queued):
                command = ['scancel', job]
                atomic(out / 'pending-cancel-intent.json', {'command': command, 'queue': queued,
                       'race_to_running_cancel_authorized': True, 'formal_array_untouched': array, 'time': time.time()})
                # Only this receipted diagnostic may be cancelled, including a race
                # to RUNNING after the pending snapshot. Preserve its partial output.
                try:
                    operation = subprocess.run(command, capture_output=True, text=True, timeout=30)
                except subprocess.TimeoutExpired:
                    time.sleep(30);continue
                atomic(out / 'pending-cancel-result.json', {'returncode': operation.returncode,
                       'stdout': operation.stdout, 'stderr': operation.stderr, 'time': time.time()})
                # Do not restore capacity until a subsequent queue/accounting read proves terminal.
            time.sleep(15)


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--plan', type=Path, required=True)
    run(p.parse_args().plan)
