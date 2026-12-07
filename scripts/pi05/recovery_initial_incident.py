"""Evidence-bound first-episode DeviceLost adjudication without fabricated progress.

The frozen incident entry requires progress.json, which is first written only
once an episode completes. This separate entry handles the narrower zero-complete
case and delegates all scheduling/retry budgets to the reviewed entries.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import recover_formal as frozen
import recovery_incident as legacy
import recovery_placement as placement
from queue_train import atomic, read, try_lock

CLASSIFICATION = legacy.CLASSIFICATION
classify = legacy.classify
archive_bytes = legacy.archive_bytes


def entry_identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def evidence_paths(result, out, job, index, number):
    assert number == 0
    return [p for p in legacy.evidence_paths(result, out, job, index, number)
            if p != result.parent / 'progress.json']


def record(plan_path, job, index):
    plan, contract = frozen.validate_plan(plan_path)
    out = plan_path.parent
    receipt = read(out / 'batch-1/receipt.json')
    assert receipt['job_id'] == job and index in receipt['indices'], 'Only first recovery attempts may be adjudicated'
    assert receipt['plan_sha256'] == frozen.sha(plan_path)
    with try_lock(out / 'dispatcher.lock') as lock:
        assert lock is not None, 'Observer must be stopped before adjudication'
        state = read(out / 'state.json')
        assert state['status'] == 'needs_attention' and str(index) not in state['routes']
        assert frozen.accounting(job)[index] == ('FAILED', '1:0')
        stopped = out / 'stopped.json'
        assert read(stopped)['error'] == repr(RuntimeError(f'Non-retryable cell {job}_{index}: FAILED/1:0'))
        result = frozen.result_path(contract, job, index)
        assert not result.exists(), 'A completed cell must never be retried for its score'
        assert not (result.parent / 'progress.json').exists(), 'Only absent initial progress is supported'
        failure = read(result.parent / 'failure.json')
        number = 0
        assert failure['requested_episodes'] == 50
        assert failure['completed_episodes'] == number and not failure['complete']
        match = re.fullmatch(r'Worker episode (\d+) PID (\d+) failed with exit 1; see (.+)', failure['error'])
        assert match and int(match[1]) == number
        log = result.parent / 'workers' / f'episode_{number:04d}.log'
        assert Path(match[3]) == log
        worker = log.with_suffix('')
        assert not (worker / 'results.json').exists()
        trace_path = worker / 'trace.jsonl'
        diagnosis = classify(log.read_text(), [json.loads(x) for x in trace_path.read_text().splitlines()])
        row = read(Path(contract['matrix']))['cells'][index]
        assert diagnosis['episode_seed'] == row['seed'] + number
        audit = out / 'attempts' / f'{job}_{index}'
        started, exit_record = read(audit / 'started.json'), read(audit / 'exit.json')
        assert started['code'] == plan['code'] and started['output'] == str(result.parent.parent)
        assert exit_record['status'] == 'command_failed' and exit_record['returncode'] == 1
        samples = [json.loads(x) for x in (audit / 'resources.jsonl').read_text().splitlines()]
        incident = out / 'incidents' / f'{job}_{index}'
        incident.mkdir(parents=True, exist_ok=True)
        archive_bytes(stopped, incident / 'stopped.original.json')
        archive_bytes(out / 'state.json', incident / 'state.original.json')
        files = evidence_paths(result, out, job, index, number)
        value = {'schema': 2, 'entry_sha256': entry_identity(), 'base_entry_sha256': legacy.entry_identity(),
                 'progress_absent': str(result.parent / 'progress.json'), 'plan_sha256': frozen.sha(plan_path),
                 'job_id': job, 'index': index, 'slurm_state': 'FAILED', 'slurm_exit_code': '1:0',
                 'diagnosis': diagnosis, 'completed_partial_episodes': number,
                 'gpu_uuid': started['uuid'], 'sampled_gpu_peak_mib': max(s['gpu_used_mib'] for s in samples),
                 'sampled_rss_peak_bytes': max(s['rss'] for s in samples),
                 'files_sha256': {str(p): frozen.sha(p) for p in files},
                 'stopped_sha256': frozen.sha(stopped), 'time': time.time(),
                 'scope': 'Only this first-attempt infrastructure failure; existing second whole-cell attempt, no added budget'}
        target = incident / 'adjudication.json'
        assert not target.exists(), 'Incident already recorded; validate and reuse it'
        atomic(target, value);target.chmod(0o444)
        return target


def validate_initial(path, plan_path, contract):
    value = read(path)
    assert value['schema'] == 2 and value['entry_sha256'] == entry_identity()
    assert value['base_entry_sha256'] == legacy.entry_identity()
    assert value['plan_sha256'] == frozen.sha(plan_path)
    assert value['diagnosis']['classification'] == CLASSIFICATION
    receipt = read(plan_path.parent / 'batch-1/receipt.json')
    assert value['job_id'] == receipt['job_id'] and value['index'] in receipt['indices']
    expected = plan_path.parent / 'incidents' / f'{value["job_id"]}_{value["index"]}' / 'adjudication.json'
    assert Path(path) == expected
    assert value['slurm_state'] == 'FAILED' and value['slurm_exit_code'] == '1:0'
    result = frozen.result_path(contract, value['job_id'], value['index'])
    number = value['completed_partial_episodes']
    assert number == 0
    assert value['progress_absent'] == str(result.parent / 'progress.json')
    assert not Path(value['progress_absent']).exists(), 'Initial progress absence changed'
    expected_files = evidence_paths(result, plan_path.parent, value['job_id'], value['index'], number)
    assert set(value['files_sha256']) == {str(p) for p in expected_files}, 'Incomplete or unexpected evidence inventory'
    assert all(frozen.sha(Path(p)) == digest for p, digest in value['files_sha256'].items()), 'Incident evidence changed'
    log = result.parent / 'workers' / f'episode_{number:04d}.log'
    trace = log.with_suffix('') / 'trace.jsonl'
    assert value['diagnosis'] == classify(log.read_text(), [json.loads(x) for x in trace.read_text().splitlines()])
    assert value['stopped_sha256'] == frozen.sha(expected.parent / 'stopped.original.json')
    assert read(expected.parent / 'stopped.original.json')['error'] == repr(
        RuntimeError(f'Non-retryable cell {value["job_id"]}_{value["index"]}: FAILED/1:0'))
    assert not result.exists(), 'Previously incomplete attempt became complete; investigate'
    return value



def dispatch(plan_path, placement_path, incidents):
    original = legacy.validate_incident
    def validate(path, plan, contract):
        if read(path).get('schema') == 2:
            return validate_initial(path, plan, contract)
        return original(path, plan, contract)
    legacy.validate_incident = validate
    try:
        placement.dispatch(plan_path, placement_path, incidents)
    finally:
        legacy.validate_incident = original
    complete = plan_path.parent / 'complete.json'
    if complete.exists():
        atomic(plan_path.parent / 'initial-incident-completion.json', {
            'entry_sha256': entry_identity(), 'complete_sha256': frozen.sha(complete),
            'incidents_sha256': {str(p): frozen.sha(p) for p in incidents}, 'time': time.time()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser();parser.add_argument('action', choices=['record', 'dispatch'])
    parser.add_argument('--plan', type=Path, required=True);parser.add_argument('--job')
    parser.add_argument('--index', type=int);parser.add_argument('--placement', type=Path)
    parser.add_argument('--incident', type=Path, nargs='+')
    args = parser.parse_args()
    if args.action == 'record':print(record(args.plan, args.job, args.index))
    else:dispatch(args.plan, args.placement, args.incident)
