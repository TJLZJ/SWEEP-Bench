"""Explicitly enabled scheduling override after independently accepted Reflex completion."""
import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import recover_formal as frozen
import recovery_placement as placement
from queue_train import atomic, read, try_lock

REFLEX = Path('/shared/public/jianzhongchen/ReflexBench/pi05/recovery-20261208-fk-v2')
REFLEX_CID = 'bec3295041917778fff266e1f69438aaff469e70c108d6c08a10064861dd143f'
PARENT_CID = '6c29d2f0ffc488652b9c6c6794f66e8fd02d4409dd37997416c77517b6bfa8e7'
REFLEX_PROTOCOL = '33864740cc65faade66e8b1fe4dce25fd28c30b059b1c44b46e241ea2c235cb7'
REFLEX_NEW_PROTOCOL = '36ff69529e7e86a161bb7150d762199ba87e8e0e63da15b64c9c01864ff7cd09'
REFLEX_GROUPS = {REFLEX_PROTOCOL: (288, 14400), REFLEX_NEW_PROTOCOL: (144, 7200)}
SUPPLEMENT_PROFILE_SHA = 'cd369526220d4cc4a6810c0d03a4fcaa3fb4b2270de6c9af9d6dd985f66dfb8f'
SUPPLEMENT_REVIEW_SHA = '0c08af00c28b783adb1a93d1f0513405cc629cdeffd448d97eac5e0ae42eadfa'
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL', 'BOOT_FAIL', 'OUT_OF_MEMORY', 'PREEMPTED'}


class AwaitingReceipt(AssertionError):
    pass


def startup_budget_proof(root, state, acceptance, receipts):
    """Only the explicitly reviewed cell454 startup-allocation replacement."""
    profile_path = root / 'startup-replacement-v2/profile.json'
    review_path = root / 'startup-replacement-v2/review.json'
    budget_path = root / 'startup-replacement-budget.json'
    assert frozen.sha(profile_path) == SUPPLEMENT_PROFILE_SHA
    assert frozen.sha(review_path) == SUPPLEMENT_REVIEW_SHA
    profile, review, report = map(read, (profile_path, review_path, budget_path))
    assert report['schema'] == 1
    assert all(x['contract_id'] == REFLEX_CID for x in (profile, review, report))
    assert profile['target_index'] == 454 and profile['max_submissions'] == 3
    assert profile['max_effective_evaluations'] == 2
    assert review['status'] == 'passed' and review['profile_sha256'] == SUPPLEMENT_PROFILE_SHA
    assert review['profile_id'] == report['supplement_id'] == profile['profile_id']
    assert report['status'] == 'verified' and report['state_status'] == state['status'] == 'complete'
    assert report['state_sha256'] == frozen.sha(root / 'recovery-state.json'), 'Stale supplemental budget audit'
    assert report['supplement_sha256'] == SUPPLEMENT_PROFILE_SHA and report['review_sha256'] == SUPPLEMENT_REVIEW_SHA
    history = state['routes']['454']
    assert len(history) == report['total_submissions'] == 3
    assert report['target_index'] == 454 and report['effective_evaluation_attempts_upper_bound'] == 2
    assert report['zero_start_allocation'] == '202583_454'
    assert report['other_cells_with_more_than_two_submissions'] == []
    assert history[:2] == profile['expected_history'], 'Original failures changed'
    assert report['history'] == history and report['selected_attempt'] == history[-1]
    assert all(len(items) <= 2 for index, items in state['routes'].items() if index != '454')
    assert history[-1]['status'] == 'complete' and history[-1]['sequence'] == 3
    replacement_path = root / 'submissions/003-receipt.json'
    replacement_intent = root / 'submissions/003-intent.json'
    replacement = read(replacement_path)
    assert replacement['job_id'] == history[-1]['job_id'] and replacement['indices'] == [454]
    assert replacement['startup_replacement_id'] == profile['profile_id']
    assert replacement['placement_wrapper_sha256'] == profile['wrapper_sha256']
    assert replacement['placement_exclude_nodes'] == ['node2', 'node4']
    assert replacement['budget_supplement'] == {'index': 454, 'max_submissions': 3, 'max_effective_evaluations': 2}
    assert '--exclude=node2,node4' in replacement['command'] and '--array=454%4' in replacement['command']
    for receipt in receipts:
        for index in receipt['indices']:
            matches = [a for a in state['routes'][str(index)] if a['job_id'] == receipt['job_id'] and a['sequence'] == receipt['sequence']]
            assert len(matches) == 1, 'Submission receipt is not represented exactly once in history'
        if receipt['sequence'] >= 3:
            assert receipt['recovery_supplement_sha256'] == SUPPLEMENT_PROFILE_SHA
            assert receipt['recovery_supplement_review_sha256'] == SUPPLEMENT_REVIEW_SHA
    submitted_indices = [i for receipt in receipts for i in receipt['indices']]
    assert submitted_indices.count(454) == 3
    assert all(submitted_indices.count(i) <= 2 for i in set(submitted_indices) if i != 454)
    expected = {'target_index': 454, 'max_submissions': 3, 'max_effective_evaluations': 2,
                'profile_sha256': SUPPLEMENT_PROFILE_SHA, 'review_sha256': SUPPLEMENT_REVIEW_SHA,
                'budget_report_sha256': frozen.sha(budget_path),
                'replacement_intent_sha256': frozen.sha(replacement_intent),
                'replacement_receipt_sha256': frozen.sha(replacement_path), 'verified': True}
    assert acceptance['budget_supplement'] == expected, 'Independent acceptance omits or mismatches budget supplement'
    return [profile_path, review_path, budget_path]


def reflex_proof(root=REFLEX):
    names = ('contract.json', 'recovery-state.json', 'accepted-routes.json', 'summary.json',
             'summary.csv', 'aggregation-protocols.json')
    paths = [root / name for name in names]
    contract, state, accepted, summary = map(read, paths[:4])
    groups = read(root / 'aggregation-protocols.json');acceptance = read(root / 'final-acceptance.json')
    paths.append(root / 'final-acceptance.json')
    assert all(x['contract_id'] == REFLEX_CID for x in (contract, state, accepted, groups, acceptance))
    assert contract['schema'] == state['schema'] == 2 and acceptance['schema'] == 1
    assert contract['parent_contract_id'] == accepted['parent_contract_id'] == PARENT_CID
    assert contract['inherited_protocol']['protocol_id'] == REFLEX_PROTOCOL
    assert contract['eval_protocol']['protocol_id'] == REFLEX_NEW_PROTOCOL
    assert acceptance['status'] == 'passed'
    assert (acceptance['models'], acceptance['cells'], acceptance['episodes']) == (15, 432, 21600)
    assert set(acceptance['snapshot_files_sha256']) == set(names)
    for name in names:
        assert acceptance['snapshot_files_sha256'][name] == frozen.sha(root / name), 'Stale independent acceptance'
    assert set(state['aggregation_snapshot_sha256']) == set(names[2:])
    for name, digest in state['aggregation_snapshot_sha256'].items():
        assert digest == acceptance['snapshot_files_sha256'][name]
    verification = acceptance['verification']
    assert verification['unique_resolved_result_paths'] == 432
    assert all(verification[k] is True for k in ('strict_task_all_h_e_mode_initial_pairing',
               'all_artifacts_verified', 'parent_and_new_receipts_unambiguous', 'all_historical_jobs_offqueue'))
    assert len(verification['protocol_groups']) == 2
    assert {x['protocol_id']: (x['cells'], x['episodes']) for x in verification['protocol_groups']} == REFLEX_GROUPS
    assert len(contract['models']) == 15 and len(contract['indices']) == len(set(contract['indices'])) == 432
    assert state['status'] == 'complete' and state['aggregated_episodes'] == 21600
    assert set(state['aggregated_models']) == set(contract['models'])
    mapping = contract['model_protocols']
    assert groups['model_protocols'] == mapping and set(mapping) == set(contract['models'])
    assert list(mapping.values()).count(REFLEX_PROTOCOL) == 10 and list(mapping.values()).count(REFLEX_NEW_PROTOCOL) == 5
    assert set(groups['models']) == set(mapping) and groups['episodes'] == 21600
    assert set(groups['groups']) == set(REFLEX_GROUPS)
    for protocol, (cells, episodes) in REFLEX_GROUPS.items():
        group = groups['groups'][protocol]
        assert (group['cells'], group['episodes']) == (cells, episodes)
        path = Path(group['summary']);assert path.resolve() == (root / 'protocol-groups' / protocol / 'summary.json').resolve()
        assert frozen.sha(path) == group['sha256'];paths.append(path)
    task_protocols = {}
    for key, model in contract['models'].items():
        assert task_protocols.setdefault(model['task'], mapping[key]) == mapping[key], 'Task spans protocol revisions'
    expected = set(map(str, contract['indices']))
    assert set(state['routes']) == set(accepted['cells']) == expected
    result_paths = set();conditions = {};cell_counts = {p: 0 for p in REFLEX_GROUPS}
    for index in expected:
        route = accepted['cells'][index];last = state['routes'][index][-1]
        assert route == last and route['status'] == 'complete' and route['episodes'] == route['videos'] == 50
        assert route['slurm'] == ['COMPLETED', '0:0'] and len(route['artifact_sha256']) == 54
        path = Path(route['result']).resolve();assert path not in result_paths, 'Duplicate resolved result path'
        result_paths.add(path)
        assert route['artifact_sha256']['results.json'] == route['result_sha256']
        row = contract['matrix']['cells'][int(index)];key = f"{row['task']}:h{row['H']}"
        protocol = mapping[key];model = contract['models'][key];cell_counts[protocol] += 1
        assert row['episodes'] == 50 and row['seed'] in (10000, 20000, 30000)
        condition = (model['checkpoint_id'], row['H'], row['E'], row['mode'])
        conditions.setdefault(condition, []).append(row['seed'])
        if protocol == REFLEX_PROTOCOL:
            assert route == contract['bootstrap_routes'][index], 'Inherited result was replaced'
    assert cell_counts == {p: n[0] for p, n in REFLEX_GROUPS.items()}
    assert len(conditions) == 144 and all(sorted(v) == [10000, 20000, 30000] for v in conditions.values())
    assert len(summary) == 144 and sum(x['episodes'] for x in summary) == 21600
    checkpoint_protocols = {v['checkpoint_id']: mapping[k] for k, v in contract['models'].items()}
    assert len(checkpoint_protocols) == 15
    assert {(x['checkpoint_id'], x['H'], x['E'], x['mode']) for x in summary} == set(conditions)
    for row in summary:
        assert row['episodes'] == 150 and row['protocol_id'] == checkpoint_protocols[row['checkpoint_id']]
        assert len(row['per_eval_seed']) == 3 and {x['seed'] for x in row['per_eval_seed']} == {10000, 20000, 30000}
        assert all(x['episodes'] == 50 for x in row['per_eval_seed'])
    jobs = {str(x['job_id']) for attempts in state['routes'].values() for x in attempts}
    # Include the original parent journal, even failed/quarantined cells never inherited by v2.
    parent = Path(contract['parent_folder']);parent_state = read(parent / 'recovery-state.json')
    assert parent_state['contract_id'] == PARENT_CID and parent_state['status'] == 'paused'
    paths.append(parent / 'recovery-state.json')
    jobs.update(str(x['job_id']) for history in parent_state['routes'].values() for x in history)
    new_receipts = []
    for folder, cid in ((root, REFLEX_CID), (parent, PARENT_CID)):
        journal = folder / 'submissions';pending = set(journal.glob('*-receipt.json'))
        for path in sorted(journal.glob('*-intent.json')):
            intent = read(path);assert intent['contract_id'] == cid
            receipt_path = path.with_name(path.name.replace('-intent.json', '-receipt.json'))
            assert receipt_path in pending, 'Ambiguous Reflex submission'
            receipt = read(receipt_path);assert all(receipt[k] == v for k, v in intent.items())
            assert isinstance(receipt['job_id'], int) and receipt['job_id'] > 0
            jobs.add(str(receipt['job_id']));paths.extend((path, receipt_path));pending.remove(receipt_path)
            if folder == root:new_receipts.append(receipt)
        assert not pending, 'Orphan Reflex receipt'
    paths.extend(startup_budget_proof(root, state, acceptance, new_receipts))
    assert jobs and all(x.isdecimal() for x in jobs)
    return {'files_sha256': {str(p): frozen.sha(p) for p in paths}, 'job_ids': sorted(jobs),
            'contract_id': REFLEX_CID, 'protocol_groups': verification['protocol_groups'],
            'models': 15, 'cells': 432, 'episodes': 21600}


def queue_rows():
    text = subprocess.check_output(['squeue', '--array', '--noheader', '--user', str(os.getuid()),
                                    '-o', '%i|%j|%T|%b|%N'], text=True, timeout=30)
    rows = [x.strip().split('|') for x in text.splitlines() if x.strip()]
    assert all(len(x) == 5 for x in rows)
    return rows


def budget(rows, sweep_jobs, reflex_jobs):
    active = 0
    for job, name, state, gres, node in rows:
        base = job.split('_')[0]
        assert base not in reflex_jobs and not name.startswith('reflex-'), 'Reflex work remains in the queue'
        allocated = state != 'PENDING' or bool(node and node != '(null)')
        if allocated and gres not in ('', 'N/A', '(null)'):
            if base not in sweep_jobs and name.startswith('sweep-recovery-'):
                raise AwaitingReceipt('Unreceipted SWEEP allocation; do not change capacity')
            assert base in sweep_jobs and gres == 'gres/gpu:1', 'Other or unknown GPU allocation'
            active += 1
    assert active <= 8, 'Eight-GPU combined budget exceeded'
    return active


def terminal_reflex(jobs):
    raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', ','.join(jobs),
                                   '-o', 'JobID,State,ExitCode'], text=True, timeout=60)
    rows = [x.strip().split('|') for x in raw.splitlines() if x.strip()]
    assert rows and all(len(x) == 3 and x[1].split()[0] in TERMINAL for x in rows)
    assert {x[0].split('_')[0] for x in rows} == set(jobs), 'Missing historical Reflex accounting'
    return raw


def receipts(plan_path):
    result = {}
    for attempt in (1, 2):
        directory = plan_path.parent / f'batch-{attempt}';path = directory / 'receipt.json'
        if (directory / 'intent.json').exists() and not path.exists():
            raise AwaitingReceipt('Unknown submission receipt; capacity is not changed')
        if not path.exists():continue
        value = read(path);assert value['plan_sha256'] == frozen.sha(plan_path)
        assert value['job_id'].isdecimal() and value['indices'] == sorted(set(value['indices']))
        assert set(value['indices']).issubset(read(plan_path)['missing_indices'])
        if attempt == 2:
            assert value['placement_sha256'] == frozen.sha(plan_path.parent / 'placement-node2.json')
            if 'retry_placement_sha256' in value:
                import recovery_retry_placement as retry_placement
                sidecar = plan_path.parent / 'retry-placement-node45.json'
                retry_placement.validate(sidecar, plan_path)
                assert value['retry_placement_sha256'] == frozen.sha(sidecar)
                assert value['retry_placement_entry_sha256'] == retry_placement.identity()
                assert value['exclude_nodes'] == ['node2', 'node3'] and value['partition'] == 'gpu'
            else:
                assert value['exclude_nodes'] == ['node2']
        result[value['job_id']] = {'attempt': attempt, 'path': str(path), 'sha256': frozen.sha(path), 'receipt': value}
    assert result
    return result


def task_indices(value, throttle):
    text = value
    if '%' in text:
        text, cap = text.rsplit('%', 1);assert cap == throttle
    text = text.removeprefix('[').removesuffix(']')
    result = set()
    for part in text.split(','):
        match = re.fullmatch(r'(\d+)(?:-(\d+))?', part);assert match
        low, high = int(match[1]), int(match[2] or match[1]);assert 0 <= low <= high < 234
        result.update(range(low, high + 1))
    return result


def array_snapshot(job, receipt, plan_path):
    raw = subprocess.check_output(['scontrol', '-o', 'show', 'job', job], text=True, timeout=30)
    rows = [dict(re.findall(r'(\S+?)=(\S*)', x)) for x in raw.strip().splitlines()]
    assert rows
    fixed = {k: v for k, v in placement.FIXED.items() if k != 'ArrayTaskThrottle'}
    for x in rows:
        assert x['ArrayJobId'] == job and x['UserId'].endswith(f'({os.getuid()})')
        assert task_indices(x['ArrayTaskId'], x['ArrayTaskThrottle']).issubset(receipt['indices'])
        assert all(x.get(k) == v for k, v in fixed.items())
        assert x['ArrayTaskThrottle'] in ('4', '8')
        expected_comment = 'sweep-recovery-plan-' + frozen.sha(plan_path)
        if 'placement_sha256' in receipt:expected_comment += ';exclude=' + ','.join(receipt['exclude_nodes'])
        assert x['Comment'] == expected_comment
        if 'retry_placement_sha256' in receipt:assert x['Partition'] == receipt['partition'] == 'gpu'
    return {'raw': raw, 'rows': rows}


def enable(plan_path, approval_note):
    assert approval_note.strip(), 'Explicit root enable instruction must be recorded'
    frozen.validate_plan(plan_path)
    placement.validate(plan_path.parent / 'placement-node2.json', plan_path)
    proof = reflex_proof();batches = receipts(plan_path)
    queue = queue_rows();budget(queue, set(batches), set(proof['job_ids']))
    accounting = terminal_reflex(proof['job_ids'])
    diagnostics = {}
    for name in ('diagnostic-seed30022', 'diagnostic-prefix38', 'diagnostic-residency-ab'):
        path = plan_path.parent / name / 'capacity.json';value = read(path)
        assert value['status'] == 'restored'
        assert value['diagnostic_accounting'][0][1:] == ['COMPLETED', '0:0']
        diagnostics[str(path)] = frozen.sha(path)
    out = plan_path.parent / 'capacity8';out.mkdir(exist_ok=True)
    with try_lock(out / 'observer.lock') as lock:
        assert lock is not None and not (out / 'authorized.json').exists()
        atomic(out / 'authorized.json', {'schema': 1, 'approval_note': approval_note, 'time': time.time(),
               'source_sha256': frozen.sha(Path(__file__)), 'original_plan_sha256': frozen.sha(plan_path),
               'placement_sha256': frozen.sha(plan_path.parent / 'placement-node2.json'),
               'baseline_concurrency': 4, 'override_concurrency': 8, 'total_gpu_budget': 8,
               'reflex': proof, 'reflex_accounting': accounting, 'queue_before': queue, 'diagnostics_sha256': diagnostics,
               'timing': 'Success completion time remains native simulation time; wall latency and throughput are capacity-dependent.'})
        (out / 'authorized.json').chmod(0o444)


def validate_authorization(plan_path):
    frozen.validate_plan(plan_path);out = plan_path.parent / 'capacity8';value = read(out / 'authorized.json')
    placement.validate(plan_path.parent / 'placement-node2.json', plan_path)
    assert value['schema'] == 1 and value['approval_note'].strip()
    assert (value['baseline_concurrency'], value['override_concurrency'], value['total_gpu_budget']) == (4, 8, 8)
    assert value['source_sha256'] == frozen.sha(Path(__file__)) and value['original_plan_sha256'] == frozen.sha(plan_path)
    assert value['placement_sha256'] == frozen.sha(plan_path.parent / 'placement-node2.json')
    for path, digest in {**value['reflex']['files_sha256'], **value['diagnostics_sha256']}.items():
        assert frozen.sha(Path(path)) == digest, 'Completion evidence changed'
    return value


def check_stop(stop):
    if stop():raise InterruptedError('Capacity observer paused before mutation')


def apply(job, binding, plan_path, authorization, stop=lambda: False):
    check_stop(stop)
    out = plan_path.parent / 'capacity8' / job;out.mkdir(exist_ok=True)
    receipt = binding['receipt'];assert frozen.sha(Path(binding['path'])) == binding['sha256']
    before = array_snapshot(job, receipt, plan_path)
    if (out / 'result.json').exists():
        assert read(out / 'result.json')['receipt_sha256'] == binding['sha256']
        assert all(x['ArrayTaskThrottle'] == '8' for x in before['rows']);return
    intent_path = out / 'intent.json'
    if not intent_path.exists():
        assert all(x['ArrayTaskThrottle'] == '4' for x in before['rows'])
        check_stop(stop)
        atomic(intent_path, {'receipt_sha256': binding['sha256'], 'before': before,
               'command': ['scontrol', 'update', f'JobId={job}', 'ArrayTaskThrottle=8'], 'time': time.time()})
        intent = read(intent_path)
        check_stop(stop)
        try:
            result = subprocess.run(intent['command'], capture_output=True, text=True, timeout=30)
            operation = {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
        except subprocess.TimeoutExpired as exc:
            operation = {'error': repr(exc)}
        atomic(out / 'operation.json', {**operation, 'time': time.time()})
    else:
        intent = read(intent_path);assert intent['receipt_sha256'] == binding['sha256']
        assert all(x['ArrayTaskThrottle'] == '8' for x in before['rows']), 'Uncertain previous override; do not repeat blindly'
    after = array_snapshot(job, receipt, plan_path)
    assert all(x['ArrayTaskThrottle'] == '8' for x in after['rows'])
    old = {x['ArrayTaskId']: x for x in intent['before']['rows']}
    for x in after['rows']:
        previous = old.get(x['ArrayTaskId'])
        if previous and previous['JobState'] == 'RUNNING' and x['JobState'] == 'RUNNING':
            assert all(x[k] == previous[k] for k in ('NodeList', 'StartTime', 'ExcNodeList'))
    queue = queue_rows();budget(queue, set(receipts(plan_path)), set(authorization['reflex']['job_ids']))
    atomic(out / 'result.json', {'receipt_sha256': binding['sha256'], 'after': after, 'queue_after': queue,
           'override_started_at': intent['time'], 'verified_at': time.time()})


def observe(plan_path):
    assert os.environ.get('TMUX')
    out = plan_path.parent / 'capacity8';cancel = {'signal': None}
    def mark(sig, _):cancel['signal'] = sig
    signal.signal(signal.SIGTERM, mark);signal.signal(signal.SIGINT, mark)
    with try_lock(out / 'observer.lock') as lock:
        assert lock is not None
        while not cancel['signal']:
            try:
                authorization = validate_authorization(plan_path);batches = receipts(plan_path)
                rows = queue_rows();budget(rows, set(batches), set(authorization['reflex']['job_ids']))
                active = {x[0].split('_')[0] for x in rows if x[0].split('_')[0] in batches}
                assert len(active) <= 1, 'Arrays must not overlap'
                for job in active:
                    check_stop(lambda: cancel['signal'])
                    apply(job, batches[job], plan_path, authorization, lambda: cancel['signal'])
                if (plan_path.parent / 'complete.json').exists():
                    complete = read(plan_path.parent / 'complete.json')
                    assert complete['episodes'] == 11700 and complete['cells'] == 234 and not active
                    atomic(out / 'complete.json', {'formal_complete_sha256': frozen.sha(plan_path.parent / 'complete.json'),
                           'authorization_sha256': frozen.sha(out / 'authorized.json'), 'time': time.time(),
                           'array_overrides': {p.parent.name: read(p) for p in out.glob('*/result.json')}})
                    return
                atomic(out / 'state.json', {'status': 'following', 'active_arrays': sorted(active), 'time': time.time()})
            except InterruptedError:
                atomic(out / 'state.json', {'status': 'paused', 'signal': cancel['signal'], 'time': time.time()})
                return
            except AwaitingReceipt as exc:
                atomic(out / 'state.json', {'status': 'waiting_receipt', 'error': repr(exc), 'time': time.time()})
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                atomic(out / 'state.json', {'status': 'waiting_accounting', 'error': repr(exc), 'time': time.time()})
            except BaseException as exc:
                atomic(out / 'state.json', {'status': 'needs_attention', 'error': repr(exc), 'time': time.time()});raise
            for _ in range(30):
                if cancel['signal']:break
                time.sleep(1)
        atomic(out / 'state.json', {'status': 'paused', 'signal': cancel['signal'], 'time': time.time()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser();parser.add_argument('action', choices=['enable', 'observe'])
    parser.add_argument('--plan', type=Path, required=True);parser.add_argument('--approval-note', default='')
    args = parser.parse_args()
    if args.action == 'enable':enable(args.plan, args.approval_note)
    else:observe(args.plan)
