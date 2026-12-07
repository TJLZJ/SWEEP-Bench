"""Remote tmux recovery with immutable original results and two bounded new attempts.

Retries are for watchdog/Slurm infrastructure failure, never for task failure or SR.
Every retry is a complete 50-episode cell in a new Slurm job directory. Historical
partial episodes stay intact and are never spliced into the final population.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time

from queue_train import atomic, read, try_lock
from formal_remote import validate_contract, result_path, validate_summary_identity
from recovery_monitor import code_identity

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED'}
RETRYABLE = {'TIMEOUT', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED'}
ORIGINAL_FIRST = '169457'
ORIGINAL_REMAINING = '169476'


class AccountingUnavailable(RuntimeError):
    pass


def query(command):
    try:
        return subprocess.check_output(command, text=True, timeout=60)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise AccountingUnavailable(f'{command[0]} unavailable: {type(exc).__name__}') from exc


def accounting_delay(state, out, cancel, error, attempt=0):
    delay = min(30 * 2 ** min(attempt, 2), 120)
    state.update(status='waiting_accounting', reason=str(error), retry_delay_seconds=delay,
                 updated_at=time.time())
    atomic(out / 'state.json', state)
    for _ in range(delay):
        if cancel['signal'] is not None:
            raise InterruptedError('Recovery paused while waiting for Slurm accounting')
        time.sleep(1)


def query_with_retry(operation, state, out, cancel):
    """Retry observation only; never submit or cancel work when accounting is unknown."""
    attempt = 0
    while True:
        if cancel['signal'] is not None:
            raise InterruptedError('Recovery paused before Slurm query')
        try:
            return operation()
        except AccountingUnavailable as exc:
            accounting_delay(state, out, cancel, exc, attempt)
            attempt += 1


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def accounting(job):
    assert re.fullmatch(r'[0-9]+', str(job))
    output = query(['sacct', '-j', str(job), '--array', '--allocations', '--noheader',
        '--parsable2', '--format=JobID%64,State%40,ExitCode'])
    rows = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        name, status, code, *_ = line.split('|')
        match = re.fullmatch(str(job) + r'_(\d+)', name)
        assert match, f'Unexpected or collapsed accounting: {name}'
        rows[int(match[1])] = (status.split()[0], code)
    return rows


def validate_cell(c, job, index):
    """Bind one complete result to this exact frozen matrix entry; no score gate."""
    path = result_path(c, job, index)
    value = read(path);cfg = value['config'];episodes = value['episodes']
    expected = read(Path(c['matrix']))['cells'][index]
    assert len(episodes) == cfg['requested_episodes'] == expected['episodes'] == 50
    for key, field in [('mode', 'inference_mode'), ('execute', 'replan_steps'), ('seed', 'seed'), ('speed', 'speed')]:
        assert cfg[field] == expected[key]
    assert cfg['task'] == 'ConveyorAxleSeat-v0' and cfg['background_scope'] == 'official_full_185'
    assert cfg['protocol'] == c['evaluation']['protocol']
    policy = cfg['policy_identity']
    assert policy['checkpoint_id'] == c['training']['checkpoint_id'] and policy['checkpoint'] == c['checkpoint']
    assert policy['protocol_id'] == c['evaluation']['protocol']['protocol_id']
    assert cfg['process_schema'] == 'isolated_episode_workers_v1' and cfg['request_id_scope'] == 'episode_seed'
    assert len(cfg['worker_pids']) == len(set(cfg['worker_pids'])) == 50
    assert [e['worker_pid'] for e in episodes] == cfg['worker_pids']
    assert [e['episode_seed'] for e in episodes] == list(range(expected['seed'], expected['seed'] + 50))
    stats = read(path.parent / 'policy-stats.json')
    assert stats['errors'] == 0 and stats['resets'] == 50 and stats['checkpoint'] == c['checkpoint']
    assert stats['predictions'] > 0 and len(stats['latencies_s']) == stats['predictions']
    assert all(math.isfinite(x) and x >= 0 for x in stats['latencies_s'])
    from summarize import aggregate
    # Native scene, PNG/RPC identity and within-cell validity; final aggregate checks all six modes/E.
    summary = aggregate([path], 50)
    assert summary['checkpoint_id'] == c['training']['checkpoint_id']
    assert summary['protocol_id'] == c['evaluation']['protocol']['protocol_id']
    files = [path, path.parent / 'policy-stats.json', path.parent / 'initial-states.jsonl', path.parent / 'trace.jsonl']
    videos = sorted((path.parent / 'videos').glob('*.mp4'))
    assert len(videos) == 50
    for number, (episode, video) in enumerate(zip(episodes, videos)):
        assert video.name == f'episode_{number:04d}.mp4'
        probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-count_frames', '-show_entries', 'stream=nb_read_frames,r_frame_rate', '-of', 'json', str(video)], text=True, timeout=60))['streams'][0]
        assert int(probe['nb_read_frames']) == episode['length'] and probe['r_frame_rate'] == '20/1'
    files += videos + sorted((path.parent / 'initial-images').glob('*.png'))
    assert len(files) == 154
    hashes = {str(p.relative_to(path.parent)): sha(p) for p in files}
    return {'job_id': str(job), 'index': index, 'result': str(path), 'artifact_sha256': hashes,
        'episodes': 50, 'accepted_at': time.time()}


def preserved(route):
    root = Path(route['result']).parent
    assert all(sha(root / name) == digest for name, digest in route['artifact_sha256'].items()), 'Preserved artifact changed'


def prepare(contract, digest):
    c = validate_contract(contract, digest)
    out = Path(c['output']) / 'recovery-v1'
    out.mkdir(exist_ok=True)
    with try_lock(out / 'prepare.lock') as lock:
        assert lock is not None
        if (out / 'plan.json').exists():
            return read(out / 'plan.json')
        assert read(Path(c['output']) / 'first/submitted.json')['job_id'] == ORIGINAL_FIRST
        assert read(Path(c['output']) / 'remaining/submitted.json')['job_id'] == ORIGINAL_REMAINING
        assert read(Path(c['output']) / 'first-cell-gate.json')['status'] == 'passed'
        before = {'first': accounting(ORIGINAL_FIRST), 'remaining': accounting(ORIGINAL_REMAINING)}
        assert set(before['first']) == {0} and set(before['remaining']) == set(range(1, 234))
        assert not any(status in ACTIVE for rows in before.values() for status, _ in rows.values())
        routes = {}
        for job, rows in [(ORIGINAL_FIRST, before['first']), (ORIGINAL_REMAINING, before['remaining'])]:
            for index, state in rows.items():
                if state == ('COMPLETED', '0:0'):
                    routes[str(index)] = validate_cell(c, job, index)
        assert len(routes) == 15, 'Historical completion set changed; inspect before recovery'
        # Check mutual pairing among all original completed cells before freezing their routes.
        from summarize import aggregate
        aggregate([Path(x['result']) for x in routes.values()], 50)
        code = code_identity()
        plan = {'schema': 1, 'contract': str(contract), 'contract_sha256': digest, 'code': code,
            'original_jobs': before, 'preserved_routes': routes,
            'missing_indices': sorted(set(range(234)) - {int(x) for x in routes}),
            'max_new_attempts': 2, 'concurrency': 4, 'partial_policy': 'retain_original_and_rerun_whole_cell',
            'created_at': time.time()}
        assert len(plan['missing_indices']) == 219
        atomic(out / 'code.json', code)
        atomic(out / 'plan.json', plan)
        (out / 'code.json').chmod(0o444);(out / 'plan.json').chmod(0o444)
        return plan


def validate_plan(path):
    plan = read(path)
    assert plan['schema'] == 1 and plan['max_new_attempts'] == 2 and plan['concurrency'] == 4
    assert plan['code'] == code_identity(), 'Recovery code changed after plan freeze'
    c = validate_contract(Path(plan['contract']), plan['contract_sha256'])
    assert Path(path).parent == Path(c['output']) / 'recovery-v1'
    assert len(plan['preserved_routes']) == 15
    assert plan['missing_indices'] == sorted(set(range(234)) - {int(x) for x in plan['preserved_routes']})
    return plan, c


def submit_once(plan_path, c, attempt, indices):
    assert attempt in (1, 2) and indices == sorted(set(indices)) and indices
    out = Path(plan_path).parent / f'batch-{attempt}'
    out.mkdir(exist_ok=True)
    receipt = out / 'receipt.json'
    if receipt.exists():
        value = read(receipt)
        assert value['indices'] == indices and value['plan_sha256'] == sha(plan_path)
        return value['job_id']
    assert not (out / 'intent.json').exists(), 'Ambiguous submission: reconcile receipt, never resubmit'
    token = sha(plan_path)[:16]
    command = [str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/pi05/recovery_monitor.py'),
        '--contract', str(Path(c['output']) / 'contract.json'), '--digest', sha(Path(c['output']) / 'contract.json'),
        '--code', str(Path(plan_path).parent / 'code.json')]
    args = ['sbatch', '--parsable', '--gres=gpu:1', '--cpus-per-task=8', '--mem=64G', '--time=04:00:00',
        '--no-requeue', f'--job-name=sweep-recovery-{token}-{attempt}', f'--comment=sweep-recovery-plan-{sha(plan_path)}',
        '--array=' + ','.join(map(str, indices)) + '%4', '--output=/shared/public/%u/SWEEP-Bench/logs/%x-%A_%a.log',
        '--wrap', shlex.join(command)]
    atomic(out / 'intent.json', {'plan_sha256': sha(plan_path), 'indices': indices, 'command': args, 'time': time.time()})
    job = subprocess.check_output(args, text=True, timeout=120).strip().split(';')[0]
    assert job.isdecimal(), 'Unknown sbatch receipt; reconcile instead of retry'
    atomic(receipt, {'plan_sha256': sha(plan_path), 'indices': indices, 'job_id': job, 'time': time.time()})
    return job


def retryable(c, job, index, status, code):
    if status in RETRYABLE:
        return True
    audit = Path(c['output']) / 'recovery-v1/attempts' / f'{job}_{index}' / 'exit.json'
    return status == 'FAILED' and code == '75:0' and audit.exists() and read(audit).get('status') == 'stalled'


def pending_indices(routes):
    return sorted(set(range(234)) - {int(index) for index in routes})


def finalize(plan, c, routes, out):
    assert not pending_indices(routes)
    for route in routes.values():
        preserved(route)
    from summarize import aggregate
    summary = aggregate([Path(routes[str(i)]['result']) for i in range(234)], 50, 'formal')
    validate_summary_identity(summary, c)
    atomic(out / 'formal-summary.json', summary)
    with (out / 'formal-summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary['cells'][0]), lineterminator='\n')
        writer.writeheader();writer.writerows(summary['cells'])
    atomic(out / 'complete.json', {'episodes': 11700, 'cells': 234, 'preserved_cells': 15,
        'protocol_id': summary['protocol_id'], 'checkpoint_id': summary['checkpoint_id'],
        'summary_sha256': sha(out / 'formal-summary.json'), 'routes': routes, 'time': time.time()})


def dispatch(plan_path):
    assert os.environ.get('TMUX'), 'Recovery dispatch must run in remote tmux'
    plan, c = validate_plan(plan_path);out = plan_path.parent
    cancel = {'signal': None}
    def mark(signum, _frame):
        cancel['signal'] = signum
    signal.signal(signal.SIGTERM, mark);signal.signal(signal.SIGINT, mark)
    with try_lock(out / 'dispatcher.lock') as lock:
        assert lock is not None, 'Recovery dispatcher already active'
        if (out / 'complete.json').exists():
            return
        assert not (out / 'stopped.json').exists(), 'Prior recovery failure requires investigation'
        state = read(out / 'state.json') if (out / 'state.json').exists() else {
            'routes': plan['preserved_routes'], 'batches': {}, 'status': 'following'}
        for index, route in plan['preserved_routes'].items():
            assert state['routes'][index] == route
            preserved(route)
        active = None
        try:
            for attempt in range(1, 3):
                key = str(attempt)
                if key in state['batches']:
                    batch = state['batches'][key];indices = batch['indices']
                else:
                    indices = pending_indices(state['routes'])
                    if not indices:
                        break
                    if cancel['signal'] is not None:
                        raise InterruptedError('Cancelled before submission')
                    # Verify frozen code/protocol again before writing submission intent.
                    validate_plan(plan_path)
                    job = submit_once(plan_path, c, attempt, indices)
                    batch = {'job_id': job, 'indices': indices}
                    state['batches'][key] = batch
                    atomic(out / 'state.json', state)
                if batch.get('complete'):
                    continue
                active = batch['job_id'];missing_since = None
                while True:
                    if cancel['signal'] is not None:
                        raise InterruptedError('Recovery cancelled')
                    rows = query_with_retry(lambda: accounting(active), state, out, cancel)
                    assert set(rows).issubset(set(indices)), 'Unexpected array index'
                    for index, (status, code) in rows.items():
                        if cancel['signal'] is not None:
                            raise InterruptedError('Recovery paused')
                        if status == 'COMPLETED' and code == '0:0':
                            if str(index) not in state['routes']:
                                state['routes'][str(index)] = validate_cell(c, active, index)
                                atomic(out / 'state.json', state)
                        elif status not in ACTIVE:
                            if not retryable(c, active, index, status, code):
                                raise RuntimeError(f'Non-retryable cell {active}_{index}: {status}/{code}')
                            if attempt == 2:
                                raise RuntimeError(f'Infrastructure retry budget exhausted: {active}_{index}')
                    state.update(status='evaluating', active_job=active, completed_cells=len(state['routes']),
                        cell_states={str(k): v for k, v in rows.items()}, updated_at=time.time())
                    atomic(out / 'state.json', state)
                    if set(rows) == set(indices) and all(s not in ACTIVE for s, _ in rows.values()):
                        break
                    queued = query_with_retry(lambda: query(['squeue', '-h', '-j', active, '-o', '%i']),
                                             state, out, cancel).strip()
                    if queued:
                        missing_since = None
                    else:
                        missing_since = missing_since or time.monotonic()
                        if time.monotonic() - missing_since > 300:
                            accounting_delay(state, out, cancel, 'Missing/unfinished Slurm accounting after 300s')
                            missing_since = None
                            continue
                    for _ in range(10):
                        if cancel['signal'] is not None:
                            raise InterruptedError('Recovery cancelled')
                        time.sleep(1)
                batch['complete'] = True;active = None
                atomic(out / 'state.json', state)
            assert not pending_indices(state['routes']), 'Incomplete after two bounded new attempts'
            finalize(plan, c, state['routes'], out)
            state.update(status='complete', updated_at=time.time());atomic(out / 'state.json', state)
        except InterruptedError as exc:
            # Stopping the observer must never cancel submitted evaluation work.
            # A restart reuses state/batch receipts, including cells still running.
            state.update(status='paused', reason=str(exc), active_job=active, updated_at=time.time())
            atomic(out / 'state.json', state)
        except BaseException as exc:
            state.update(status='needs_attention', reason=repr(exc), active_job=active, updated_at=time.time())
            atomic(out / 'state.json', state)
            atomic(out / 'stopped.json', {'error': repr(exc), 'active_job': active, 'time': time.time()})
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'dispatch'])
    parser.add_argument('--contract', type=Path)
    parser.add_argument('--digest')
    parser.add_argument('--plan', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        value = prepare(args.contract, args.digest)
        print(json.dumps({'preserved': len(value['preserved_routes']), 'missing': len(value['missing_indices'])}))
    else:
        dispatch(args.plan)


if __name__ == '__main__':
    main()
