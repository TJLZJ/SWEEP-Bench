"""One isolated diagnostic episode; never a formal result or a retry route."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time
import urllib.request

from queue_train import atomic, read
import recover_formal as frozen
import recovery_monitor as monitor


def nonfinite(value, path=''):
    if isinstance(value, float):
        return [path] if not math.isfinite(value) else []
    if isinstance(value, dict):
        return sum((nonfinite(v, path + '/' + str(k)) for k, v in value.items()), [])
    if isinstance(value, (tuple, list)):
        return sum((nonfinite(v, path + '/' + str(k)) for k, v in enumerate(value)), [])
    return []


class Recorder:
    def __init__(self, path):
        self.stream = path.open('x', buffering=1)
        self.step = 0

    def emit(self, phase, **fields):
        self.stream.write(json.dumps({'phase': phase, 'step': self.step, 'time': time.time(),
                                      **fields}, allow_nan=True) + '\n')
        self.stream.flush();os.fsync(self.stream.fileno())

    def read_value(self, name, getter, plain):
        self.emit('state_read_before', name=name)
        try:
            value = plain(getter())
        except BaseException as exc:
            self.emit('state_read_error', name=name, error=repr(exc))
            raise
        self.emit('state_read_after', name=name, value=value, nonfinite=nonfinite(value))
        return value

    def snapshot(self, env, plain, point):
        self.emit(point)
        self.read_value(point + '/physics', env.get_state_dict, plain)
        for name, sensor in sorted(env._sensors.items()):
            self.read_value(point + '/camera/' + name,
                            lambda sensor=sensor: sensor.camera.get_global_pose().raw_pose, plain)


def install_hooks(base, recorder, plain):
    old_step, old_sensor = base.step, base._get_obs_sensor_data

    def step(env, action, *args, **kwargs):
        recorder.step += 1
        recorder.read_value('command', lambda: action, plain)
        recorder.snapshot(env, plain, 'before_physics')
        recorder.emit('native_step_enter')
        try:
            result = old_step(env, action, *args, **kwargs)
        except BaseException as exc:
            recorder.emit('native_step_error', error=repr(exc));raise
        recorder.emit('native_step_exit')
        return result

    def sensor(env, *args, **kwargs):
        recorder.snapshot(env, plain, 'after_physics_before_render')
        recorder.emit('native_render_enter')
        try:
            result = old_sensor(env, *args, **kwargs)
        except BaseException as exc:
            recorder.emit('native_render_error', error=repr(exc));raise
        recorder.emit('native_render_exit')
        recorder.snapshot(env, plain, 'after_render')
        return result

    base.step, base._get_obs_sensor_data = step, sensor
    return old_step, old_sensor


def worker(output, port):
    # Load all frozen imports first, then add diagnostic reads around its native calls.
    evaluation = runpy.run_path(str(monitor.ROOT / 'scripts/pi05/evaluate.py'), run_name='diagnostic_evaluate')
    from mani_skill.envs.sapien_env import BaseEnv
    recorder = Recorder(output / 'state-phases.jsonl')
    recorder.read_value('allocated_gpu_uuid',
                        lambda: str(evaluation['torch'].cuda.get_device_properties(0).uuid), str)
    old_step, old_sensor = install_hooks(BaseEnv, recorder, evaluation['plain'])
    sys.argv = ['evaluate.py', '--server-url', f'http://127.0.0.1:{port}',
                '--output', str(output / 'episodes/workers/episode_0000'), '--mode', 'async',
                '--execute', '3', '--seed', '30022', '--episodes', '1', '--speed', '0.125',
                '--backgrounds', 'passing']
    try:
        evaluation['main']()
    finally:
        BaseEnv.step, BaseEnv._get_obs_sensor_data = old_step, old_sensor
        recorder.stream.close()


def session(output, contract):
    # The same port lock namespace and server invocation as frozen evaluate.sbatch.
    lock_root = Path('/shared/public') / os.environ['USER'] / '.locks/pi05-ports'
    base = 20000 + (os.getuid() - 2001) * 50
    lock_root.mkdir(parents=True, exist_ok=True)
    lock = None
    for port in range(base + 3, base + 50):
        candidate = (lock_root / f'{os.uname().nodename.split(".")[0]}-{port}.lock').open('a')
        try:
            fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock = candidate;break
        except BlockingIOError:
            candidate.close()
    assert lock is not None, 'No diagnostic policy port available'
    command = ['bash', 'scripts/pi05/run_python.sh', 'scripts/pi05/policy_server.py',
               '--checkpoint', contract['checkpoint'], '--port', str(port),
               '--run-id', os.environ['SLURM_JOB_ID'], '--ready-file', str(output / 'server-ready.json')]
    server = None
    try:
        with (output / 'server.log').open('x') as log:
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(900):
                assert server.poll() is None, 'Policy server exited; inspect preserved server.log'
                if (output / 'server-ready.json').exists():
                    with opener.open(f'http://127.0.0.1:{port}/info', timeout=2) as response:
                        info = json.load(response)
                    assert info['run_id'] == os.environ['SLURM_JOB_ID']
                    assert info['checkpoint'] == str(Path(contract['checkpoint']).resolve())
                    atomic(output / 'policy-info.json', info);break
                time.sleep(1)
            else:
                raise TimeoutError('Policy server did not become ready')
            code = subprocess.call([sys.executable, __file__, 'worker', '--output', str(output), '--port', str(port)])
            return code
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:server.wait(timeout=5)
            except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
        lock.close()


def run(plan_path, source_sha256):
    assert frozen.sha(Path(__file__)) == source_sha256, 'Diagnostic source changed after submission'
    _, contract = frozen.validate_plan(plan_path)
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_ARRAY_TASK_ID')
    output = plan_path.parent / 'diagnostic-seed30022' / os.environ['SLURM_JOB_ID']
    output.mkdir(parents=True, exist_ok=False)
    atomic(output / 'identity.json', {'diagnostic_only': True, 'seed': 30022, 'mode': 'async',
           'execute': 3, 'speed': .125, 'plan_sha256': frozen.sha(plan_path),
           'source_sha256': frozen.sha(Path(__file__)), 'frozen_code': monitor.code_identity(),
           'node': os.uname().nodename, 'time': time.time()})
    env = dict(os.environ)
    env.update(MS_ASSET_DIR='/shared/public/' + os.environ['USER'] + '/SWEEP-Bench/assets/maniskill',
        XDG_CACHE_HOME='/shared/public/' + os.environ['USER'] + '/SWEEP-Bench/assets/cache',
        TORCH_HOME=str(Path.home() / '.cache/torch'),
        PI05_PYTHON=str(Path.home() / 'Projects/ReflexBench/.pi05-venv/bin/python'),
        OPENPI_DATA_HOME='/shared/public/' + os.environ['USER'] + '/ReflexBench/pi05/openpi-cache',
        TMPDIR=str(monitor.ROOT / '.tmp'), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
        XLA_PYTHON_CLIENT_PREALLOCATE='false', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
        NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
        SWEEP_EVAL_PROTOCOL_ID=contract['evaluation']['protocol']['protocol_id'],
        SWEEP_CHECKPOINT_ID=contract['training']['checkpoint_id'],
        SWEEP_RECOVERY_DIAGNOSTICS=str(output / 'diagnostics'),
        PYTHONPATH=str(monitor.ROOT / 'scripts/pi05/recovery_diagnostics') + os.pathsep + str(monitor.ROOT))
    cancel = {'signal': None}
    def mark(sig, _):cancel['signal'] = sig
    signal.signal(signal.SIGTERM, mark);signal.signal(signal.SIGINT, mark)
    command = [sys.executable, __file__, 'session', '--output', str(output), '--plan', str(plan_path)]
    try:
        code = monitor.run_guarded(command, output, output / 'diagnostics', cancel, env=env, cwd=monitor.ROOT)
        status = 'complete' if code == 0 else 'command_failed'
    except monitor.Stalled as exc:
        code, status = 75, 'stalled';atomic(output / 'watchdog.json', {'error': str(exc)})
    except InterruptedError:
        code, status = 130, 'cancelled'
    atomic(output / 'exit.json', {'returncode': code, 'status': status, 'time': time.time()})
    return code


def main():
    p = argparse.ArgumentParser();p.add_argument('action', choices=['run', 'session', 'worker'])
    p.add_argument('--plan', type=Path);p.add_argument('--output', type=Path);p.add_argument('--port', type=int)
    p.add_argument('--source-sha256')
    a = p.parse_args()
    if a.action == 'run':return run(a.plan, a.source_sha256)
    if a.action == 'session':return session(a.output, frozen.validate_plan(a.plan)[1])
    worker(a.output, a.port);return 0


if __name__ == '__main__':raise SystemExit(main())
