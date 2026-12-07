"""Diagnostic A/B: exact simulator prefix, without/with idle warmed policy server.

No formal results or retry routes are written. A then B run in fresh processes
on one allocation; B is skipped if A fails. Two passes do not establish a fix.
"""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

import recover_formal as frozen
import recovery_monitor as monitor
import replay_prefix38 as replay
from queue_train import atomic, read

REPLAY_SHA = '173b8b99d5d99a9b3f47cb07d0b499b786735efa05a46a1295b88b8b1d223134'


def stamp():
    return {'time': time.time(), 'monotonic_ns': time.monotonic_ns()}


def read_optional(path):
    try:return {'value': Path(path).read_text()}
    except OSError as exc:return {'unavailable': repr(exc)}


def process_memory(pid):
    root = Path('/proc') / str(pid)
    result = {'status': read_optional(root / 'status'), 'cgroup': read_optional(root / 'cgroup')}
    for line in result['cgroup'].get('value', '').splitlines():
        hierarchy, controllers, relative = line.split(':', 2)
        if hierarchy == '0' and not controllers:
            base = (Path('/sys/fs/cgroup') / relative.lstrip('/')).resolve()
            # Never escape the cgroup filesystem when a namespace reports ../.
            if base.is_relative_to('/sys/fs/cgroup'):
                result['cgroup_v2'] = {name: read_optional(base / name) for name in
                    ('memory.current', 'memory.max', 'memory.events', 'memory.pressure')}
    return result


def gpu_processes(xml):
    root = ET.fromstring(xml)
    gpus = root.findall('gpu');assert len(gpus) == 1
    gpu = gpus[0]
    return {'uuid': gpu.findtext('uuid'),
            'fb_memory_usage': {x.tag: x.text for x in gpu.findall('fb_memory_usage/*')},
            'processes': [{x.tag: x.text for x in p} for p in gpu.findall('processes/process_info')],
            'processes_status': gpu.findtext('processes')}


class ResourceSampler:
    def __init__(self, output, uuid):
        self.stream = (output / 'process-resources.jsonl').open('x', buffering=1)
        self.uuid = uuid

    def __call__(self, pid):
        rows = monitor.descendants(pid, monitor.proc_table())
        result = {**stamp(), 'root_pid': pid, 'processes':
            {str(p): {**identity, **process_memory(p)} for p, identity in rows.items()},
            'host_meminfo': read_optional('/proc/meminfo'),
            'host_memory_pressure': read_optional('/proc/pressure/memory')}
        try:
            raw = subprocess.check_output(['nvidia-smi', '-i', self.uuid, '-q', '-x'], text=True, timeout=5)
            result['gpu'] = gpu_processes(raw)
            assert result['gpu']['uuid'] == self.uuid
        except (OSError, subprocess.SubprocessError, ET.ParseError, AssertionError) as exc:
            result['gpu_unavailable'] = repr(exc)
        result['sample_finished'] = stamp()
        self.stream.write(json.dumps(result) + '\n');self.stream.flush()


def rpc(port, endpoint):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f'http://127.0.0.1:{port}{endpoint}', timeout=5) as response:return json.load(response)


def idle_gate(info, stats, contract):
    assert info['checkpoint'] == str(Path(contract['checkpoint']).resolve())
    assert info['checkpoint_id'] == contract['training']['checkpoint_id']
    assert info['protocol_id'] == contract['evaluation']['protocol']['protocol_id']
    assert info['run_id'] == os.environ['SLURM_JOB_ID']
    assert stats['predictions'] == stats['resets'] == stats['errors'] == 0
    assert set(stats['warmup_s']) == {'sync', 'rtc'}


def resident_gate(xml, uuid, pid):
    gpu = gpu_processes(xml)
    assert gpu['uuid'] == uuid
    rows = [x for x in gpu['processes'] if x.get('pid') == str(pid) and 'C' in x.get('type', '')]
    assert len(rows) == 1, 'Cannot prove server CUDA residency on allocated GPU'
    value = rows[0].get('used_memory', '').split()
    assert len(value) == 2 and value[1] == 'MiB' and int(value[0]) > 0, 'No positive server GPU memory evidence'
    return {'gpu_uuid': uuid, 'process': rows[0], **stamp()}


def resident_evidence(pid):
    uuid = os.environ['SWEEP_DIAGNOSTIC_GPU_UUID']
    xml = subprocess.check_output(['nvidia-smi', '-i', uuid, '-q', '-x'], text=True, timeout=10)
    result = resident_gate(xml, uuid, pid)
    identity = monitor.proc_table().get(pid)
    assert identity is not None and identity['state'] != 'Z'
    return {**result, 'pid_identity': identity}


@contextmanager
def resident_server(output, contract):
    # Identical lock namespace, interpreter launcher, arguments and warmup entry
    # as evaluate.sbatch. policy_server.py itself does sync then RTC warmup.
    lock_root = Path('/shared/public') / os.environ['USER'] / '.locks/pi05-ports'
    lock_root.mkdir(parents=True, exist_ok=True)
    base = 20000 + (os.getuid() - 2001) * 50
    lock = None
    for port in range(base + 3, base + 50):
        candidate = (lock_root / f'{os.uname().nodename.split(".")[0]}-{port}.lock').open('a')
        try:fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB);lock = candidate;break
        except BlockingIOError:candidate.close()
    assert lock is not None
    server = None
    try:
        with (output / 'server.log').open('x') as log:
            command = ['bash', 'scripts/pi05/run_python.sh', 'scripts/pi05/policy_server.py',
                '--checkpoint', contract['checkpoint'], '--port', str(port),
                '--run-id', os.environ['SLURM_JOB_ID'], '--ready-file', str(output / 'server-ready.json')]
            atomic(output / 'server-intent.json', {'command': command, **stamp()})
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                assert server.poll() is None, 'Server exited during warmup'
                if (output / 'server-ready.json').exists():break
                time.sleep(1)
            else:raise TimeoutError('Server warmup exceeded original 900 second allowance')
            info, before = rpc(port, '/info'), rpc(port, '/stats')
            idle_gate(info, before, contract)
            assert info['pid'] == server.pid
            residency_before = resident_evidence(server.pid)
            atomic(output / 'server-before.json', {'info': info, 'stats': before, 'residency': residency_before, **stamp()})
            yield server
            assert server.poll() is None, 'Resident server exited during replay'
            after = rpc(port, '/stats');idle_gate(info, after, contract)
            residency_after = resident_evidence(server.pid)
            assert residency_after['pid_identity']['start'] == residency_before['pid_identity']['start']
            atomic(output / 'server-after.json', {'info': info, 'stats': after, 'residency': residency_after, **stamp()})
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:server.wait(timeout=5)
            except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
        lock.close()


def worker(output, prefix):
    assert frozen.sha(monitor.ROOT / 'scripts/pi05/replay_prefix38.py') == REPLAY_SHA
    import diagnose_render
    original = diagnose_render.Recorder
    class TimedRecorder(original):
        def emit(self, phase, **fields):
            if phase == 'state_read_after' and fields.get('name') == 'allocated_gpu_uuid':
                assert fields['value'].removeprefix('GPU-') == os.environ['SWEEP_DIAGNOSTIC_GPU_UUID'].removeprefix('GPU-')
            super().emit(phase, monotonic_ns=time.monotonic_ns(), **fields)
    diagnose_render.Recorder = TimedRecorder
    try:replay.worker(output, prefix)
    finally:diagnose_render.Recorder = original


def invoke_worker(output, prefix):
    return subprocess.call([sys.executable, __file__, 'worker', '--output', str(output), '--prefix', str(prefix)])


def session(output, prefix, contract, arm):
    atomic(output / 'session.json', {'arm': arm, 'server_resident': arm == 'B', 'worker_loads_model': False,
                                  'pid': os.getpid(), **stamp()})
    if arm == 'B':
        with resident_server(output, contract):return invoke_worker(output, prefix)
    assert arm == 'A'
    return invoke_worker(output, prefix)


def verify_result(output, prefix, uuid=None):
    directory = output / 'episodes/workers/episode_0000'
    rows = [json.loads(x) for x in (directory / 'trace.jsonl').read_text().splitlines()]
    assert len(rows) == 38
    expected = replay.reconstruct(read(prefix))
    assert [{k: x[k] for k in expected[0]} for x in rows] == expected
    assert read(output / 'initial-gate.json')['passed']
    assert read(directory / 'results.json')['steps'] == 38
    phases = [json.loads(x) for x in (output / 'state-phases.jsonl').read_text().splitlines()]
    observed = [x['value'] for x in phases if x['phase'] == 'state_read_after' and x.get('name') == 'allocated_gpu_uuid']
    assert len(observed) == 1 and observed[0].removeprefix('GPU-') == uuid.removeprefix('GPU-')
    return {'steps': 38, 'exact_actions': True, 'initial_gate': True}


def run(plan, expected_sha):
    assert frozen.sha(Path(__file__)) == expected_sha
    _, contract = frozen.validate_plan(plan)
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_ARRAY_TASK_ID')
    output = plan.parent / 'diagnostic-residency-ab' / os.environ['SLURM_JOB_ID']
    output.mkdir(parents=True, exist_ok=False)
    prefix = plan.parent / 'diagnostic-seed30022/trace-prefix38.json'
    assert frozen.sha(prefix) == replay.PREFIX_SHA
    replay.reconstruct(read(prefix))
    assert frozen.sha(monitor.ROOT / 'scripts/pi05/replay_prefix38.py') == REPLAY_SHA
    uuid = subprocess.check_output(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
        '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=10).strip()
    assert uuid.startswith('GPU-') and '\n' not in uuid
    atomic(output / 'identity.json', {'diagnostic_only': True, 'source_sha256': expected_sha,
        'replay_sha256': REPLAY_SHA, 'hook_sha256': replay.HOOK_SHA, 'prefix_sha256': replay.PREFIX_SHA,
        'gpu_uuid': uuid, 'plan_sha256': frozen.sha(plan), 'node': os.uname().nodename,
        'limitation': 'Sequential A/B; idle model residency, not concurrent inference. Two passes are not a fix.', **stamp()})
    env = dict(os.environ)
    env.update(MS_ASSET_DIR='/shared/public/' + os.environ['USER'] + '/SWEEP-Bench/assets/maniskill',
        XDG_CACHE_HOME='/shared/public/' + os.environ['USER'] + '/SWEEP-Bench/assets/cache',
        TORCH_HOME=str(Path.home() / '.cache/torch'), TMPDIR=str(monitor.ROOT / '.tmp'),
        PI05_PYTHON=str(Path.home() / 'Projects/ReflexBench/.pi05-venv/bin/python'),
        OPENPI_DATA_HOME='/shared/public/' + os.environ['USER'] + '/ReflexBench/pi05/openpi-cache',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', XLA_PYTHON_CLIENT_PREALLOCATE='false',
        HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
        SWEEP_EVAL_PROTOCOL_ID=contract['evaluation']['protocol']['protocol_id'],
        SWEEP_CHECKPOINT_ID=contract['training']['checkpoint_id'],
        SWEEP_DIAGNOSTIC_GPU_UUID=uuid,
        PYTHONPATH=str(monitor.ROOT / 'scripts/pi05/recovery_diagnostics') + os.pathsep + str(monitor.ROOT))
    cancel = {'signal': None}
    def mark(sig, _):cancel['signal'] = sig
    signal.signal(signal.SIGTERM, mark);signal.signal(signal.SIGINT, mark)
    accepted = {}
    for arm in ('A', 'B'):
        out = output / arm;out.mkdir()
        env['SWEEP_RECOVERY_DIAGNOSTICS'] = str(out / 'diagnostics')
        sampler = ResourceSampler(out, uuid)
        command = [sys.executable, __file__, 'session', '--output', str(out), '--plan', str(plan),
                   '--prefix', str(prefix), '--arm', arm]
        try:
            code = monitor.run_guarded(command, out, out / 'diagnostics', cancel, env=env,
                                       cwd=monitor.ROOT, sample=sampler)
            status = 'complete' if code == 0 else 'command_failed'
        except monitor.Stalled as exc:
            code, status = 75, 'stalled';atomic(out / 'watchdog.json', {'error': str(exc)})
        except InterruptedError:code, status = 130, 'cancelled'
        finally:sampler.stream.close()
        atomic(out / 'exit.json', {'returncode': code, 'status': status, **stamp()})
        if code:
            atomic(output / 'incomplete.json', {'arm': arm, 'remaining_arms_skipped': True, **stamp()});return code
        accepted[arm] = verify_result(out, prefix, uuid)
        atomic(out / 'verification.json', {**accepted[arm], 'server_resident': arm == 'B', **stamp()})
        # run_guarded has synchronously cleaned/reaped the entire previous tree.
    atomic(output / 'comparison.json', {'diagnostic_only': True, 'arms': accepted,
        'conclusion': 'Not reproduced under these instrumented sequential conditions; not proof of repair.', **stamp()})
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('action', choices=['run', 'session', 'worker'])
    p.add_argument('--plan', type=Path);p.add_argument('--source-sha256');p.add_argument('--output', type=Path)
    p.add_argument('--prefix', type=Path);p.add_argument('--arm', choices=['A', 'B'])
    a = p.parse_args()
    if a.action == 'run':raise SystemExit(run(a.plan, a.source_sha256))
    if a.action == 'session':raise SystemExit(session(a.output, a.prefix, frozen.validate_plan(a.plan)[1], a.arm))
    worker(a.output, a.prefix)
