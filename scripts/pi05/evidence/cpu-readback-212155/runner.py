"""Standalone one-frame compatibility diagnostic. Never submits or evaluates policy."""
import argparse
import faulthandler
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time
import types
from readback import require, compare_camera

HERE = Path(__file__).resolve().parent
REPO = Path('/shared/home/jianzhongchen/Projects/SWEEP-Bench')
OUTPUT_ROOT = Path('/shared/public/jianzhongchen/SWEEP-Bench/pi05/diagnostics/cpu-readback-compat-v1')
WORKER_ENV = {'PYTHONHASHSEED': '0', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
    'MS_ASSET_DIR': '/shared/public/jianzhongchen/SWEEP-Bench/assets/maniskill',
    'XDG_CACHE_HOME': '/shared/public/jianzhongchen/SWEEP-Bench/assets/cache',
    'TORCH_HOME': '/shared/home/jianzhongchen/.cache/torch', 'TMPDIR': str(REPO / '.tmp'),
    'PYTHONPATH': str(REPO) + os.pathsep + str(REPO / 'scripts/pi05')}

def worker_environment():
    return {**os.environ, **WORKER_ENV}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):digest.update(block)
    return digest.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False);f.flush();os.fsync(f.fileno())
def state_sha(value):return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def allocation():
    job = os.environ.get('SLURM_JOB_ID', '')
    require(job.isdecimal() and not os.environ.get('SLURM_ARRAY_TASK_ID'), 'Standalone Slurm job required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '') not in ('', '-1'), 'Allocated GPU required')
    require(os.environ.get('PYTHONHASHSEED') == '0', 'Diagnostic hash order must be explicitly fixed to 0')
    return job

def validate_manifest(path, digest):
    require(Path(path).resolve() == HERE / 'manifest.json' and sha(path) == digest, 'Manifest identity drift')
    m = read(path)
    require(m['diagnostic_only'] and m['scope'] == 'one_reset_frame_all_five_cameras_no_actions', 'Scope drift')
    require(m['seed'] == 30028 and m['speed'] == .125, 'Scene target drift')
    for name, value in m['bundle_files'].items():
        p = (HERE / name).resolve();require(p.is_relative_to(HERE), 'Bundle path escape')
        require(sha(p) == value, 'Bundle drift: ' + name)
    for name, value in m['source_files'].items():require(sha(name) == value, 'Source drift: ' + name)
    for name, value in m['original_artifacts'].items():require(sha(name) == value, 'Original evidence drift')
    require({k: importlib.metadata.version(k) for k in m['versions']} == m['versions'], 'Installed version drift')
    sys.path.insert(0, str(REPO / 'scripts/pi05'))
    from protocol import identity
    require(identity() == m['formal_protocol'], 'Underlying formal code drift')
    return m

def initial_gate(current, reference, images, old_images):
    import numpy as np
    require(reference['episode_seed'] == 30028, 'Wrong reference seed')
    require(current == reference['state'] and state_sha(current) == reference['initial_state_sha256'], 'Initial state mismatch')
    require(set(images) == set(old_images) == set(current['initial_images_sha256']), 'Initial view coverage mismatch')
    for k in images:
        require(hashlib.sha256(images[k].tobytes()).hexdigest() == current['initial_images_sha256'][k], 'Image hash mismatch')
        require(np.array_equal(images[k], old_images[k]), 'Initial RGB differs')

def worker(manifest, digest, output):
    job = allocation();m = validate_manifest(manifest, digest)
    require(output.resolve() == OUTPUT_ROOT / job / 'worker', 'Output outside isolated diagnostic directory')
    stack = (output / f'{os.getpid()}.stack.log').open('x')
    faulthandler.enable(stack, all_threads=True);faulthandler.register(signal.SIGUSR1, file=stack, all_threads=True)
    write(output / f'{os.getpid()}.ready.json', {'pid': os.getpid(), 'ppid': os.getppid(), 'sigusr1_registered': True})
    env = None
    try:
        ev = types.SimpleNamespace(**runpy.run_path(str(REPO / 'scripts/pi05/evaluate.py'), run_name='readback_compat_evaluator'))
        from mani_skill.utils.structs.render_camera import RenderCamera
        from mani_skill.render import SAPIEN_RENDER_SYSTEM
        from pairing import load_png
        ev.torch.set_num_threads(4);pci = ev.verify_gpu();device = ev.torch.device('cuda:0')
        gpu = {'uuid': str(ev.torch.cuda.get_device_properties(0).uuid), 'pci': pci, 'cuda_device': str(device)}
        write(output / 'gpu.json', gpu)
        pool = ev.resolve_background_pool('passing');require(len(pool) == 185, 'Asset pool drift')
        dr = ev.build_randomization_config(ev.get_task('ConveyorAxleSeat-v0').env_cls, True);dr.speed_range = (.125, .125)
        env = ev.make_env('ConveyorAxleSeat-v0', 'panda_wristcam', 1, control_mode='pd_joint_pos', randomization=dr,
                          background_pool=pool, platform_style='box', early_fail=True)
        obs, _ = env.reset(seed=30028, options={'reconfigure': True});task = env.unwrapped
        require(task.num_envs == 1 and task.control_freq == 20 and not task.scene.gpu_sim_enabled, 'Task branch drift')
        require(SAPIEN_RENDER_SYSTEM == '3.0' and task.backend.sim_backend == 'physx_cpu' and task.backend.render_backend == 'sapien_cuda', 'Backend drift')
        require(task.backend.render_device.is_cuda() and task.backend.render_device.pci_string.lower() == pci.lower(), 'Render device drift')
        prompt = str(getattr(task, 'episode_prompts', [task.prompt])[0]);images = ev.images_from_obs(obs)
        initial = {'render_identity': ev.render_snapshot(task, obs), 'official_provenance': ev.plain(ev.dataclasses.asdict(ev.episode_provenance(task, 0, reset_index=0, reconfigure_index=0, prompt=prompt))),
                   'physics': ev.plain(task.get_state_dict()), 'prompt': prompt, 'background': ev.plain(task.background),
                   'belt_velocity': ev.plain([b.velocity for b in task._velocity_belts]),
                   'initial_images_sha256': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in images.items()}}
        reference = read(HERE / 'fixture/initial-states.jsonl')
        old_images = {k: load_png(HERE / 'fixture' / f'30028-{k}.png', reference['state']['initial_images_sha256'][k]) for k in images}
        initial_gate(initial, reference, images, old_images)
        write(output / 'initial-gate.json', {'passed': True, 'initial_state_sha256': state_sha(initial), 'rgb_exact': True})
        require(initial['render_identity']['cameras'] == m['camera_identity'], 'Camera/shader identity drift')
        sensors = task.scene.sensors;require(set(sensors) == set(m['expected_textures']), 'Five-camera coverage drift')
        visual = task.obs_mode_struct.visual
        flags = {k: bool(getattr(visual, k)) for k in ('rgb', 'depth', 'position', 'segmentation', 'normal', 'albedo')}
        require(flags == m['observation_flags'], 'Requested visual modalities drift')
        original = RenderCamera.get_picture;results = {}
        before_state = ev.plain(task.get_state_dict())
        with (output / 'events.jsonl').open('x', buffering=1) as events, (output / 'progress.jsonl').open('x', buffering=1) as progress:
            for name, sensor in sensors.items():
                def event(operation, phase, texture):
                    events.write(json.dumps({'monotonic_ns': time.monotonic_ns(), 'camera': name, 'operation': operation, 'phase': phase, 'texture': texture}) + '\n');events.flush()
                results[name] = compare_camera(sensor, RenderCamera, original, flags, device, pci, SAPIEN_RENDER_SYSTEM, m['expected_textures'][name], event)
                # Preserve explicit original renderer synchronization; no capture or env.step here.
                ev.torch.cuda.synchronize()
                for raw in results[name]['raw'].values():
                    config = m['camera_identity'][name]
                    require(raw['original']['metadata']['shape'] == [1, config['height'], config['width'], 4], 'Unexpected raw image dimensions')
                write(output / f'camera-{name}.json', results[name])
                progress.write(json.dumps({'camera': name, 'comparison_passed': results[name]['passed']}) + '\n');progress.flush()
                require(results[name]['passed'], 'Raw or transformed same-frame data mismatch: ' + name)
        require(RenderCamera.get_picture is original, 'Isolated patch did not restore')
        after_state = ev.plain(task.get_state_dict());require(before_state == after_state, 'Physics state changed during readback')
        write(output / 'result.json', {'diagnostic_only': True, 'scope': m['scope'], 'passed': True, 'cameras': len(results),
            'textures': sum(len(x['raw']) for x in results.values()), 'physics_unchanged': True, 'actions': 0,
            'same_frame_only': True, 'policy_loaded': False, 'formal_result': False, 'root_cause_fixed': False,
            'limits': 'One reset frame; duplicate readbacks and CPU copies change synchronization/wall time. No claim about dynamic frames, reliability, task SR, policy latency, or native-failure repair.'})
    finally:
        try:
            if env is not None:env.close()
        finally:
            faulthandler.unregister(signal.SIGUSR1);faulthandler.disable();stack.close()

def supervise(command, output, cancelled, *, startup=1800, stall=300, wall=2100, poll=1, dump_wait=2, env=None):
    from recovery_monitor import proc_table, descendants, clean_tree, collect_diagnostics
    proc = None;known = {};started = last = time.monotonic();previous = None;code = 1
    try:
        with (output / 'worker.log').open('x') as log:
            proc = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
            known = descendants(proc.pid, proc_table())
            while True:
                known.update(descendants(proc.pid, proc_table()))
                if cancelled():code = 130;break
                rc = proc.poll()
                if rc is not None:code = rc;break
                now = time.monotonic()
                current = tuple((n, (output/n).stat().st_size if (output/n).exists() else -1) for n in ('initial-gate.json', 'progress.jsonl', 'result.json'))
                if current != previous:previous, last = current, now
                if now-started >= wall or now-last >= (stall if (output/'initial-gate.json').exists() else startup):
                    collect_diagnostics(known, output, 'compatibility diagnostic deadline')
                    deadline = time.monotonic() + min(max(dump_wait, 0), 2)
                    while time.monotonic() < deadline and not cancelled():time.sleep(min(.02, max(0, deadline-time.monotonic())))
                    code = 130 if cancelled() else 75;break
                time.sleep(poll)
    finally:
        if proc is not None:clean_tree(proc, known)
    write(output / 'exit.json', {'returncode': code, 'diagnostic_only': True});return code

def run(manifest, digest, review_sha):
    job = allocation();m = validate_manifest(manifest, digest)
    review = HERE / 'review.json';require(sha(review) == review_sha, 'Independent review identity drift')
    v = read(review);require(v['status'] == 'passed' and v['manifest_sha256'] == digest, 'Review does not approve this manifest')
    output = OUTPUT_ROOT / job;output.mkdir(parents=True, exist_ok=False)
    write(output/'identity.json', {'job': job, 'manifest_sha256': digest, 'review_sha256': review_sha, 'diagnostic_only': True,
                                  'scope': m['scope'], 'worker_environment': WORKER_ENV, 'hashseed': '0, explicit diagnostic configuration; original unknown'})
    worker_dir = output/'worker';worker_dir.mkdir();cancel = {'signal': None}
    def stop(sig, _):cancel['signal'] = sig
    old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        code = supervise([sys.executable, str(HERE/'runner.py'), 'worker', '--manifest', str(manifest), '--digest', digest, '--output', str(worker_dir)], worker_dir, lambda: cancel['signal'] is not None, env=worker_environment())
        require(code == 0 and read(worker_dir/'result.json')['passed'], 'Compatibility worker failed or incomplete')
        write(output/'compatibility.json', {'passed': True, 'diagnostic_only': True, 'formal_result': False, 'scope': m['scope'], 'root_cause_fixed': False})
    finally:
        for s, handler in old.items():signal.signal(s, handler)

if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('action', choices=['run', 'worker']);p.add_argument('--manifest', type=Path, required=True);p.add_argument('--digest', required=True);p.add_argument('--review-sha');p.add_argument('--output', type=Path);a=p.parse_args()
    if a.action == 'run':run(a.manifest, a.digest, a.review_sha)
    else:worker(a.manifest, a.digest, a.output)
