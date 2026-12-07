"""Audited node2 exclusion; preserve frozen workers, receipts and retry budget."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

import recover_formal as frozen
import recovery_incident as incident
from queue_train import atomic, read, try_lock

NODE = 'node2'
SOURCE = 'https://github.com/SchedMD/slurm/blob/slurm-23-11-11-1/src/slurmctld/job_mgr.c#L13873-L13904'
FIXED = {'TimeLimit': '04:00:00', 'Requeue': '0', 'NumNodes': '1', 'NumCPUs': '8',
         'CPUs/Task': '8', 'MinMemoryNode': '64G', 'TresPerNode': 'gres/gpu:1', 'ArrayTaskThrottle': '4'}


def identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def configure(plan_path):
    frozen.validate_plan(plan_path)
    out = plan_path.parent;path = out / 'placement-node2.json'
    if path.exists():
        validate(path, plan_path)
        return path
    assert not (out / 'batch-2/intent.json').exists() and not (out / 'batch-2/receipt.json').exists()
    evidence = [out / 'incidents/194482_21/adjudication.json',
                out / 'attempts/194482_33/started.json', out / 'attempts/194482_33/diagnostics/stall.json',
                out / 'attempts/194482_33/cleanup-verification.json',
                out / 'gpu-diagnostics/197317-GPU-9a17672c-2930-2114-4922-a8be782571ad.json']
    a, b = read(evidence[0]), read(evidence[1])
    assert a['gpu_uuid'] == b['uuid'] == 'GPU-9a17672c-2930-2114-4922-a8be782571ad'
    assert read(evidence[-1])['node'] == NODE
    value = {'schema': 1, 'source_sha256': identity(), 'plan_sha256': frozen.sha(plan_path),
             'exclude_nodes': [NODE], 'retry_attempt': 2, 'max_new_attempts': 2, 'concurrency': 4,
             'reason': 'Same allocated GPU: native DeviceLost and native render-camera stall on different seeds',
             'evidence_sha256': {str(p): frozen.sha(p) for p in evidence}, 'time': time.time()}
    atomic(path, value);path.chmod(0o444)
    return path


def validate(path, plan_path):
    _, contract = frozen.validate_plan(plan_path)
    value = read(path)
    assert Path(path) == plan_path.parent / 'placement-node2.json'
    assert value['schema'] == 1 and value['source_sha256'] == identity()
    assert value['plan_sha256'] == frozen.sha(plan_path)
    assert value['exclude_nodes'] == [NODE] and value['retry_attempt'] == value['max_new_attempts'] == 2
    assert value['concurrency'] == 4
    assert value['evidence_sha256'] and all(frozen.sha(Path(p)) == h for p, h in value['evidence_sha256'].items())
    return value, contract


def submit(plan_path, contract, attempt, indices, placement_path, original):
    assert attempt in (1, 2)
    if attempt == 1:
        return original(plan_path, contract, attempt, indices)
    validate(placement_path, plan_path)
    assert indices and indices == sorted(set(indices))
    out = plan_path.parent / 'batch-2';out.mkdir(exist_ok=True)
    binding = {'plan_sha256': frozen.sha(plan_path), 'placement_sha256': frozen.sha(placement_path),
               'indices': indices, 'exclude_nodes': [NODE]}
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
    args = ['sbatch', '--parsable', f'--exclude={NODE}', '--gres=gpu:1', '--cpus-per-task=8', '--mem=64G',
            '--time=04:00:00', '--no-requeue', f'--job-name=sweep-recovery-{token}-2',
            f'--comment=sweep-recovery-plan-{frozen.sha(plan_path)};exclude={NODE}',
            '--array=' + ','.join(map(str, indices)) + '%4',
            '--output=/shared/public/%u/SWEEP-Bench/logs/%x-%A_%a.log', '--wrap', shlex.join(command)]
    atomic(out / 'intent.json', {**binding, 'command': args, 'time': time.time()})
    job = subprocess.check_output(args, text=True, timeout=120).strip().split(';')[0]
    assert job.isdecimal(), 'Uncertain receipt; never retry submission blindly'
    atomic(receipt, {**binding, 'job_id': job, 'time': time.time()})
    return job


def dispatch(plan_path, placement_path, incidents):
    assert os.environ.get('TMUX')
    validate(placement_path, plan_path)
    out = plan_path.parent
    with try_lock(out / 'dispatcher.lock') as lock:
        assert lock is not None, 'Pause the existing observer before switching entrypoints'
        atomic(out / 'placement-observer.json', {'source_sha256': identity(),
               'placement_sha256': frozen.sha(placement_path), 'incident_paths': [str(p) for p in incidents],
               'time': time.time()})
    original = frozen.submit_once
    frozen.submit_once = lambda p, c, a, rows: submit(p, c, a, rows, placement_path, original)
    try:
        incident.dispatch(plan_path, incidents)
    finally:
        frozen.submit_once = original
    if (out / 'complete.json').exists():
        atomic(out / 'placement-completion.json', {'source_sha256': identity(),
               'complete_sha256': frozen.sha(out / 'complete.json'), 'placement_sha256': frozen.sha(placement_path),
               'time': time.time()})


def job_info(job, index):
    raw = subprocess.check_output(['scontrol', '-o', 'show', 'job', f'{job}_{index}'], text=True, timeout=30)
    assert len(raw.strip().splitlines()) == 1
    fields = dict(re.findall(r'(\S+?)=(\S*)', raw))
    assert fields['ArrayJobId'] == job and fields['ArrayTaskId'] == str(index)
    assert fields['UserId'].endswith(f'({os.getuid()})')
    assert all(fields.get(k) == v for k, v in FIXED.items()), 'Unexpected resource/throttle contract'
    return {'raw': raw, 'fields': fields}


def hostnames(value):
    if value in ('', '(null)'):
        return []
    names = subprocess.check_output(['scontrol', 'show', 'hostnames', value], text=True, timeout=30).splitlines()
    assert all(re.fullmatch(r'[a-zA-Z0-9_.-]+', x) for x in names)
    return sorted(set(names))


def excluded(fields):
    return hostnames(fields['ExcNodeList'])


def pending_plan(plan_path, placement_path):
    validate(placement_path, plan_path)
    out = plan_path.parent / 'pending-node2-exclusion';out.mkdir(exist_ok=True)
    target = out / 'plan.json'
    if target.exists():
        assert read(target)['placement_sha256'] == frozen.sha(placement_path)
        return target
    version = subprocess.check_output(['scontrol', '--version'], text=True, timeout=30).strip()
    assert version == 'slurm-wlm 23.11.11', 'Recheck pending-only controller semantics for another version'
    config = subprocess.check_output(['scontrol', 'show', 'config'], text=True, timeout=30)
    assert re.search(r'^SLURM_VERSION\s*=\s*23\.11\.11\s*$', config, re.MULTILINE)
    receipt = read(plan_path.parent / 'batch-1/receipt.json');job = receipt['job_id']
    listing = subprocess.check_output(['squeue', '--array', '--noheader', '-j', job, '-o', '%i|%T'],
                                      text=True, timeout=30)
    rows = []
    for line in listing.splitlines():
        key, status = line.strip().split('|')
        if status != 'PENDING':
            continue
        match = re.fullmatch(re.escape(job) + r'_(\d+)', key)
        assert match
        index = int(match[1]);assert index in receipt['indices']
        before = job_info(job, index)
        assert before['fields']['Comment'] == 'sweep-recovery-plan-' + frozen.sha(plan_path)
        if before['fields']['JobState'] != 'PENDING':
            continue
        old = excluded(before['fields']);new = sorted(set(old) | {NODE})
        rows.append({'index': index, 'logical_job_id': key, 'before': before,
                     'old_excluded': old, 'new_excluded': new,
                     'command': ['scontrol', 'update', f'JobId={key}', 'ExcNodeList=' + ','.join(new)]})
        time.sleep(.05)
    rows.sort(key=lambda row: row['index'])
    value = {'schema': 1, 'source_sha256': identity(), 'placement_sha256': frozen.sha(placement_path),
             'original_plan_sha256': frozen.sha(plan_path), 'job_id': job, 'version': version,
             'pending_only_safety_reference': SOURCE, 'rows': rows, 'time': time.time()}
    atomic(target, value);target.chmod(0o444)
    return target


def apply_one(change, job, out):
    """No hold/cancel/requeue/NodeList action; controller rejects a running race."""
    index = change['index'];logical = f'{job}_{index}'
    assert change['logical_job_id'] == logical
    command = ['scontrol', 'update', f'JobId={logical}', 'ExcNodeList=' + ','.join(change['new_excluded'])]
    assert change['command'] == command
    assert change['new_excluded'] == sorted(set(change['old_excluded']) | {NODE})
    directory = out / logical;directory.mkdir(exist_ok=True)
    result_path = directory / 'result.json'
    if result_path.exists():
        return read(result_path)
    assert not (directory / 'intent.json').exists(), 'Uncertain prior update; reconcile before continuing'
    before = job_info(job, index)
    if before['fields']['JobState'] != 'PENDING':
        result = {'status': 'skipped_not_pending', 'observed': before}
        atomic(result_path, result);return result
    assert excluded(before['fields']) == change['old_excluded'], 'Placement changed since snapshot'
    assert before['fields']['Comment'] == change['before']['fields']['Comment'], 'Job identity changed'
    atomic(directory / 'intent.json', {'before': before, 'command': command, 'time': time.time()})
    operation = subprocess.run(command, capture_output=True, text=True, timeout=30)
    after = job_info(job, index)
    result = {'returncode': operation.returncode, 'stdout': operation.stdout, 'stderr': operation.stderr,
              'after': after, 'time': time.time()}
    if operation.returncode == 0:
        assert excluded(after['fields']) == change['new_excluded'], 'Placement update not observed'
        assert NODE not in hostnames(after['fields'].get('NodeList', '')), 'Unexpected allocation on excluded node'
        # Changes to required resources/throttle were rejected by job_info above.
        result['status'] = 'updated'
    else:
        assert after['fields']['JobState'] != 'PENDING', 'Unexpected failure while still pending'
        assert excluded(after['fields']) == change['old_excluded'], 'Unexpected partial placement mutation'
        result['status'] = 'skipped_race_left_pending'
    atomic(result_path, result)
    return result


def pending_apply(plan_path, placement_path, change_path):
    validate(placement_path, plan_path)
    value = read(change_path)
    assert change_path == plan_path.parent / 'pending-node2-exclusion/plan.json'
    assert value['schema'] == 1 and value['source_sha256'] == identity()
    assert value['placement_sha256'] == frozen.sha(placement_path)
    assert value['original_plan_sha256'] == frozen.sha(plan_path)
    receipt = read(plan_path.parent / 'batch-1/receipt.json')
    assert value['job_id'] == receipt['job_id']
    indices = [x['index'] for x in value['rows']]
    assert len(indices) == len(set(indices)) and set(indices).issubset(receipt['indices'])
    out = change_path.parent
    with try_lock(out / 'apply.lock') as lock:
        assert lock is not None
        results = {}
        for change in value['rows']:
            results[str(change['index'])] = apply_one(change, value['job_id'], out)
            time.sleep(.05)
        atomic(out / 'complete.json', {'change_plan_sha256': frozen.sha(change_path),
               'results': results, 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['configure', 'dispatch', 'pending-plan', 'pending-apply'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--placement', type=Path)
    parser.add_argument('--incident', nargs='+', type=Path)
    parser.add_argument('--change-plan', type=Path)
    args = parser.parse_args()
    if args.action == 'configure':print(configure(args.plan))
    elif args.action == 'dispatch':dispatch(args.plan, args.placement, args.incident)
    elif args.action == 'pending-plan':print(pending_plan(args.plan, args.placement))
    else:pending_apply(args.plan, args.placement, args.change_plan)


if __name__ == '__main__':main()
