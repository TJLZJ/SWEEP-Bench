"""Explicit, evidence-bound adjudication without changing queued recovery code.

This entrypoint only adds a manually recorded first-attempt DeviceLost incident
to the frozen dispatcher's retry predicate. The existing two-attempt budget,
complete-cell validation and Slurm receipts remain authoritative.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import recover_formal as frozen
from queue_train import atomic, read, try_lock

CLASSIFICATION = 'sapien_vulkan_device_lost'
TERMINAL_ERROR = 'RuntimeError: vk::Device::waitForFences: ErrorDeviceLost'


def entry_identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def classify(log, trace):
    lines = log.rstrip().splitlines()
    assert lines and lines[-1] == TERMINAL_ERROR, 'Not the reviewed terminal DeviceLost signature'
    for frame in ('Traceback (most recent call last):', 'env.step(action)',
                  'mani_skill/sensors/camera.py', 'mani_skill/utils/structs/render_camera.py',
                  'get_picture_cuda(name).torch()'):
        assert frame in log, f'Missing native rendering frame: {frame}'
    actions = [x for x in trace if x['event'] == 'action']
    assert actions and [x['step'] for x in actions] == list(range(1, len(actions) + 1))
    assert len({x['episode_seed'] for x in trace}) == 1
    return {'classification': CLASSIFICATION, 'episode_seed': actions[-1]['episode_seed'],
            'last_completed_step': actions[-1]['step'], 'attempted_step': actions[-1]['step'] + 1,
            'last_completed_sim_seconds': actions[-1]['time_s']}


def archive_bytes(source, destination):
    """Preserve the exact stopped/state bytes before removing the stop flag."""
    data = source.read_bytes()
    if destination.exists():
        assert destination.read_bytes() == data
        return
    with destination.open('xb') as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())
    destination.chmod(0o444)


def evidence_paths(result, out, job, index, number):
    log = result.parent / 'workers' / f'episode_{number:04d}.log'
    worker = log.with_suffix('')
    audit = out / 'attempts' / f'{job}_{index}'
    incident = out / 'incidents' / f'{job}_{index}'
    return [result.parent / 'progress.json', result.parent / 'failure.json', log, worker / 'trace.jsonl',
            worker / 'initial-states.jsonl', result.parent.parent / 'server.log',
            audit / 'started.json', audit / 'exit.json', audit / 'resources.jsonl',
            incident / 'stopped.original.json', incident / 'state.original.json']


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
        progress = read(result.parent / 'progress.json')
        failure = read(result.parent / 'failure.json')
        number = progress['completed_episodes']
        assert 0 <= number < progress['requested_episodes'] == 50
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
        value = {'schema': 1, 'entry_sha256': entry_identity(), 'plan_sha256': frozen.sha(plan_path),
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


def validate_incident(path, plan_path, contract):
    value = read(path)
    assert value['schema'] == 1 and value['entry_sha256'] == entry_identity()
    assert value['plan_sha256'] == frozen.sha(plan_path)
    assert value['diagnosis']['classification'] == CLASSIFICATION
    receipt = read(plan_path.parent / 'batch-1/receipt.json')
    assert value['job_id'] == receipt['job_id'] and value['index'] in receipt['indices']
    expected = plan_path.parent / 'incidents' / f'{value["job_id"]}_{value["index"]}' / 'adjudication.json'
    assert Path(path) == expected
    assert value['slurm_state'] == 'FAILED' and value['slurm_exit_code'] == '1:0'
    result = frozen.result_path(contract, value['job_id'], value['index'])
    number = value['completed_partial_episodes']
    assert 0 <= number < 50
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


def retry_predicate(original, incidents):
    allowed = {(v['job_id'], v['index'], v['slurm_state'], v['slurm_exit_code']) for v in incidents}
    def retryable(contract, job, index, status, code):
        return original(contract, job, index, status, code) or (job, index, status, code) in allowed
    return retryable


def dispatch(plan_path, incident_paths):
    assert os.environ.get('TMUX'), 'Incident observer must run in remote tmux'
    _, contract = frozen.validate_plan(plan_path)
    out = plan_path.parent
    incidents = [validate_incident(p, plan_path, contract) for p in incident_paths]
    assert incidents and len({(v['job_id'], v['index']) for v in incidents}) == len(incidents)
    with try_lock(out / 'dispatcher.lock') as lock:
        assert lock is not None
        stopped = out / 'stopped.json'
        if stopped.exists():
            digest = frozen.sha(stopped)
            assert any(v['stopped_sha256'] == digest for v in incidents), 'Unadjudicated stop; fail closed'
            # The byte-exact archived copy was just revalidated above.
            stopped.unlink()
            directory_fd = os.open(out, os.O_RDONLY)
            try:os.fsync(directory_fd)
            finally:os.close(directory_fd)
        atomic(out / 'incident-observer.json', {'entry_sha256': entry_identity(),
               'incident_paths': [str(p) for p in incident_paths], 'time': time.time()})
    original = frozen.retryable
    frozen.retryable = retry_predicate(original, incidents)
    try:
        frozen.dispatch(plan_path)
    finally:
        frozen.retryable = original
    if (out / 'complete.json').exists():
        atomic(out / 'incident-completion.json', {'entry_sha256': entry_identity(),
               'complete_sha256': frozen.sha(out / 'complete.json'), 'plan_sha256': frozen.sha(plan_path),
               'incidents_sha256': {str(p): frozen.sha(p) for p in incident_paths}, 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['record', 'dispatch'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--job')
    parser.add_argument('--index', type=int)
    parser.add_argument('--incident', nargs='+', type=Path)
    args = parser.parse_args()
    if args.action == 'record':
        print(record(args.plan, args.job, args.index))
    else:
        dispatch(args.plan, args.incident)


if __name__ == '__main__':
    main()
