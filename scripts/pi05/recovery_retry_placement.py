"""Audited placement for only the second whole-cell recovery attempt."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import time

import recover_formal as frozen
import recovery_incident as legacy
import recovery_initial_incident as initial
import recovery_placement as placement
from queue_train import atomic, read, try_lock

EXCLUDED = ['node2', 'node3']
ALLOWED = ['node4', 'node5']
GPU = 'GPU-2ea2886e-efdd-a3d5-8070-40da4f2180f3'


def identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def partition_nodes():
    raw = subprocess.check_output(['sinfo', '-p', 'gpu', '-N', '-h', '-o', '%N'], text=True, timeout=30)
    assert sorted(set(raw.split())) == EXCLUDED + ALLOWED, 'Partition membership changed; re-review placement'
    return raw


def validate(path, plan_path):
    placement.validate(plan_path.parent / 'placement-node2.json', plan_path)
    plan, contract = frozen.validate_plan(plan_path);value = read(path)
    assert path == plan_path.parent / 'retry-placement-node45.json'
    assert value['schema'] == 1 and value['source_sha256'] == identity()
    assert value['plan_sha256'] == frozen.sha(plan_path)
    assert value['baseline_placement_sha256'] == frozen.sha(plan_path.parent / 'placement-node2.json')
    assert value['exclude_nodes'] == EXCLUDED and value['eligible_nodes'] == ALLOWED
    assert value['attempt'] == value['max_new_attempts'] == 2 and value['concurrency'] == 4
    evidence = [plan_path.parent / f'incidents/194482_{i}/adjudication.json' for i in (42, 73)]
    assert value['evidence_sha256'] == {str(p): frozen.sha(p) for p in evidence}
    a = legacy.validate_incident(evidence[0], plan_path, contract)
    b = initial.validate_initial(evidence[1], plan_path, contract)
    assert a['gpu_uuid'] == b['gpu_uuid'] == GPU
    assert (a['job_id'], a['index'], b['job_id'], b['index']) == ('194482', 42, '194482', 73)
    return value


def configure(plan_path):
    placement.validate(plan_path.parent / 'placement-node2.json', plan_path)
    out = plan_path.parent;path = out / 'retry-placement-node45.json'
    with try_lock(out / 'dispatcher.lock') as lock:
        assert lock is not None, 'Pause observer before configuring second-attempt placement'
        if path.exists():validate(path, plan_path);return path
        assert not (out / 'batch-2/intent.json').exists() and not (out / 'batch-2/receipt.json').exists()
        nodes = partition_nodes()
        evidence = [out / f'incidents/194482_{i}/adjudication.json' for i in (42, 73)]
        value = {'schema': 1, 'source_sha256': identity(), 'plan_sha256': frozen.sha(plan_path),
            'baseline_placement_sha256': frozen.sha(out / 'placement-node2.json'),
            'exclude_nodes': EXCLUDED, 'eligible_nodes': ALLOWED, 'attempt': 2,
            'max_new_attempts': 2, 'concurrency': 4, 'partition_snapshot': nodes,
            'evidence_sha256': {str(p): frozen.sha(p) for p in evidence}, 'time': time.time(),
            'scope': 'Only future second attempts; no changes to extant RUNNING/PENDING jobs'}
        # Validate the incident evidence before writing the sidecar.
        _, contract = frozen.validate_plan(plan_path)
        a = legacy.validate_incident(evidence[0], plan_path, contract)
        b = initial.validate_initial(evidence[1], plan_path, contract)
        assert a['gpu_uuid'] == b['gpu_uuid'] == GPU
        atomic(path, value);path.chmod(0o444);validate(path, plan_path)
        return path


def submit(plan_path, contract, attempt, indices, placement_path, original):
    assert attempt in (1, 2)
    if attempt == 1:
        return original(plan_path, contract, attempt, indices)
    sidecar = plan_path.parent / 'retry-placement-node45.json'
    validate(sidecar, plan_path)
    partition_nodes()
    assert indices and indices == sorted(set(indices))
    out = plan_path.parent / 'batch-2';out.mkdir(exist_ok=True)
    binding = {'plan_sha256': frozen.sha(plan_path), 'placement_sha256': frozen.sha(placement_path),
               'indices': indices, 'exclude_nodes': EXCLUDED, 'partition': 'gpu',
               'retry_placement_sha256': frozen.sha(sidecar), 'retry_placement_entry_sha256': identity()}
    receipt = out / 'receipt.json'
    if receipt.exists():
        value = read(receipt)
        assert all(value.get(k) == v for k, v in binding.items()), 'Receipt placement mismatch'
        return value['job_id']
    assert not (out / 'intent.json').exists(), 'Ambiguous submission; reconcile without resubmitting'
    token = frozen.sha(plan_path)[:16]
    command = [str(frozen.ROOT / '.venv/bin/python'), str(frozen.ROOT / 'scripts/pi05/recovery_monitor.py'),
               '--contract', str(Path(contract['output']) / 'contract.json'), '--digest',
               frozen.sha(Path(contract['output']) / 'contract.json'), '--code', str(plan_path.parent / 'code.json')]
    args = ['sbatch', '--parsable', '--partition=gpu', '--exclude=' + ','.join(EXCLUDED), '--gres=gpu:1', '--cpus-per-task=8', '--mem=64G',
            '--time=04:00:00', '--no-requeue', f'--job-name=sweep-recovery-{token}-2',
            f'--comment=sweep-recovery-plan-{frozen.sha(plan_path)};exclude=' + ','.join(EXCLUDED),
            '--array=' + ','.join(map(str, indices)) + '%4',
            '--output=/shared/public/%u/SWEEP-Bench/logs/%x-%A_%a.log', '--wrap', shlex.join(command)]
    atomic(out / 'intent.json', {**binding, 'command': args, 'time': time.time()})
    job = subprocess.check_output(args, text=True, timeout=120).strip().split(';')[0]
    assert job.isdecimal(), 'Uncertain receipt; never retry submission blindly'
    atomic(receipt, {**binding, 'job_id': job, 'time': time.time()})
    return job



def dispatch(plan_path, incidents):
    assert os.environ.get('TMUX')
    sidecar = plan_path.parent / 'retry-placement-node45.json';validate(sidecar, plan_path)
    original = placement.submit
    placement.submit = submit
    try:
        initial.dispatch(plan_path, plan_path.parent / 'placement-node2.json', incidents)
    finally:
        placement.submit = original
    complete = plan_path.parent / 'complete.json'
    if complete.exists():
        atomic(plan_path.parent / 'retry-placement-completion.json', {
            'source_sha256': identity(), 'placement_sha256': frozen.sha(sidecar),
            'complete_sha256': frozen.sha(complete), 'time': time.time()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser();parser.add_argument('action', choices=['configure', 'dispatch'])
    parser.add_argument('--plan', type=Path, required=True);parser.add_argument('--incident', nargs='+', type=Path)
    args = parser.parse_args()
    if args.action == 'configure':print(configure(args.plan))
    else:dispatch(args.plan, args.incident)
