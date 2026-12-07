"""Protocol-external stall watchdog around the unchanged evaluation entrypoint.

Progress means evaluation artifacts, never periodic resource samples or log noise.
Nothing changes the actions, seeds, simulator, success rule or frozen RGB tolerance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from queue_train import atomic

ROOT = Path(__file__).resolve().parents[2]
RECOVERY_FILES = ('recovery_monitor.py', 'recover_formal.py', 'recovery_diagnostics/sitecustomize.py')


class Stalled(RuntimeError):
    pass


def code_identity():
    return {name: hashlib.sha256((ROOT / 'scripts/pi05' / name).read_bytes()).hexdigest() for name in RECOVERY_FILES}


def proc_table():
    rows = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(') ', 1)[1].split()
            rows[int(path.parent.name)] = {'state': fields[0], 'ppid': int(fields[1]),
                'pgid': int(fields[2]), 'start': int(fields[19])}
        except (OSError, ValueError, IndexError):
            pass
    return rows


def descendants(root, table):
    chosen = {root}
    while True:
        more = {pid for pid, row in table.items() if row['ppid'] in chosen} - chosen
        if not more:
            return {pid: table[pid] for pid in chosen if pid in table}
        chosen.update(more)


def same_process(pid, prior, table):
    return pid in table and table[pid]['start'] == prior.get('start') and table[pid]['state'] != 'Z'


def clean_tree(proc, known, grace=5):
    """Reap separate worker sessions too; never kill a reused PID or unrelated group."""
    deadline = time.monotonic() + grace
    while True:
        table = proc_table()
        for pid, identity in list(known.items()):
            if same_process(pid, identity, table):
                known.update(descendants(pid, table))
        live = {pid: row for pid, row in known.items() if same_process(pid, row, table)}
        if not live:
            break
        sig = signal.SIGKILL if time.monotonic() >= deadline else signal.SIGTERM
        for pid in live:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        proc.poll()
        if sig == signal.SIGKILL:
            break
        time.sleep(.05)
    proc.wait(timeout=5)


def progress_fingerprint(output):
    """Observe one active worker and published cell artifacts, bounded to O(1) paths."""
    progress = output / 'episodes/progress.json'
    index = 0
    if progress.exists():
        index = json.loads(progress.read_text()).get('completed_episodes', 0)
    worker = output / 'episodes/workers' / f'episode_{index:04d}'
    paths = [output / 'server-ready.json', progress, worker / 'initial-states.jsonl',
             worker / 'trace.jsonl', worker / 'results.json', worker / 'policy-stats.json',
             worker / 'videos/episode_0000.mp4', output / 'episodes/results.json']
    values = []
    for p in paths:
        try:
            s = p.stat()
            values.append((str(p), s.st_size))
        except FileNotFoundError:
            pass
    trace = worker / 'trace.jsonl'
    stepping = trace.exists() and trace.stat().st_size > 0
    return (index, tuple(values)), stepping


def collect_diagnostics(known, directory, reason):
    table = proc_table()
    rows = {}
    for pid, identity in known.items():
        if not same_process(pid, identity, table):
            continue
        row = dict(table[pid])
        for name in ('wchan', 'stack'):
            try:
                row[name] = (Path('/proc') / str(pid) / name).read_text()[:4000]
            except OSError as exc:
                row[name] = type(exc).__name__
        rows[str(pid)] = row
        if (directory / f'{pid}.ready.json').exists():
            try:
                os.kill(pid, signal.SIGUSR1)
            except ProcessLookupError:
                pass
    atomic(directory / 'stall.json', {'reason': reason, 'time': time.time(), 'processes': rows})


def run_guarded(command, output, diagnostics, cancel, *, startup_timeout=1800, step_timeout=300,
                poll_interval=2, grace=5, env=None, cwd=None, sample=None):
    diagnostics.mkdir(parents=True, exist_ok=True)
    # Deferred signal flags are tested after Popen returns, avoiding the child-handle race.
    proc = subprocess.Popen(command, start_new_session=True, env=env, cwd=cwd)
    known = descendants(proc.pid, proc_table())
    previous = None
    last_progress = time.monotonic()
    try:
        while True:
            table = proc_table()
            if proc.pid in table:
                known.update(descendants(proc.pid, table))
            if cancel['signal'] is not None:
                raise InterruptedError(f'Cancelled by signal {cancel["signal"]}')
            code = proc.poll()
            if code is not None:
                return code
            current, stepping = progress_fingerprint(output)
            if current != previous:
                previous, last_progress = current, time.monotonic()
            timeout = step_timeout if stepping else startup_timeout
            if time.monotonic() - last_progress > timeout:
                reason = f'No evaluation progress for {timeout}s; worker_index={current[0]}, stepping={stepping}'
                collect_diagnostics(known, diagnostics, reason)
                # Give registered Python signal handlers time to dump all threads before TERM.
                time.sleep(min(2, grace))
                raise Stalled(reason)
            if sample:
                sample(proc.pid)
            time.sleep(poll_interval)
    finally:
        clean_tree(proc, known, grace)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--digest', required=True)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--diagnostic-seed', type=int)
    args = parser.parse_args()
    assert code_identity() == json.loads(args.code.read_text()), 'Recovery code changed'
    from formal_remote import validate_contract, result_path
    from formal_monitor import tree_rss
    c = validate_contract(args.contract, args.digest)
    index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    job = os.environ['SLURM_ARRAY_JOB_ID']
    row = json.loads(Path(c['matrix']).read_text())['cells'][index]
    output = result_path(c, job, index).parent.parent
    command = ['bash', 'scripts/pi05/evaluate_matrix.sbatch', c['matrix'], c['matrix_sha256']]
    if args.diagnostic_seed is not None:
        assert index == 1 and args.diagnostic_seed == 10036
        command = ['bash', 'scripts/pi05/evaluate.sbatch', c['checkpoint'], row['mode'], str(row['execute']),
                   str(args.diagnostic_seed), '1', str(row['speed']), row['backgrounds']]
        output = output.with_name(output.name.replace(f'-s{row["seed"]}-', f'-s{args.diagnostic_seed}-'))
    audit = Path(c['output']) / 'recovery-v1/attempts' / f'{job}_{index}'
    audit.mkdir(parents=True, exist_ok=False)
    diagnostics = audit / 'diagnostics'
    diagnostics.mkdir()
    cancel = {'signal': None}
    def mark(signum, _frame):
        cancel['signal'] = signum
    signal.signal(signal.SIGTERM, mark)
    signal.signal(signal.SIGINT, mark)
    env = dict(os.environ)
    env['SWEEP_RECOVERY_DIAGNOSTICS'] = str(diagnostics)
    env['PYTHONPATH'] = str(ROOT / 'scripts/pi05/recovery_diagnostics') + os.pathsep + env.get('PYTHONPATH', '')
    # Direct diagnostic entrypoint needs the same frozen IDs set by evaluate_matrix.sbatch.
    env['SWEEP_EVAL_PROTOCOL_ID'] = c['evaluation']['protocol']['protocol_id']
    env['SWEEP_CHECKPOINT_ID'] = c['training']['checkpoint_id']
    uuid = subprocess.check_output([str(ROOT / '.venv/bin/python'), '-c',
        'import torch;u=str(torch.cuda.get_device_properties(0).uuid);print(u if u.startswith("GPU-") else "GPU-"+u)'], text=True).strip()
    atomic(audit / 'started.json', {'time': time.time(), 'output': str(output), 'code': code_identity(),
        'diagnostic_seed': args.diagnostic_seed, 'uuid': uuid, 'startup_timeout': 1800, 'step_timeout': 300})
    samples = []
    with (audit / 'resources.jsonl').open('x') as stream:
        def sample(pid):
            used, total = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=memory.used,memory.total',
                '--format=csv,noheader,nounits'], text=True, timeout=15).strip().split(',')
            value = {'time': time.time(), 'gpu_used_mib': int(used), 'gpu_total_mib': int(total), 'rss': tree_rss(pid)}
            samples.append(value);stream.write(json.dumps(value) + '\n');stream.flush()
        try:
            code = run_guarded(command, output, diagnostics, cancel, env=env, cwd=ROOT, sample=sample)
            status = 'complete' if code == 0 else 'command_failed'
        except Stalled as exc:
            code, status = 75, 'stalled'
            atomic(audit / 'watchdog.json', {'error': str(exc), 'time': time.time()})
        except InterruptedError:
            code, status = 130, 'cancelled'
        except BaseException as exc:
            atomic(audit / 'error.json', {'error': repr(exc), 'time': time.time()})
            raise
    atomic(audit / 'exit.json', {'returncode': code, 'status': status, 'time': time.time(),
        'output': str(output), 'samples': len(samples), 'sampled_gpu_peak_mib': max((s['gpu_used_mib'] for s in samples), default=0)})
    raise SystemExit(code)


if __name__ == '__main__':
    main()
