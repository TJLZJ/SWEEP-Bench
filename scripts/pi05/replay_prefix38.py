"""One pure-simulator replay of the recorded prefix; never a formal result."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time
import types

import recovery_monitor as monitor
import recover_formal as frozen
from queue_train import atomic, read

HOOK_SHA = 'aea55f50a23f6e0654d9c3649c198282dc4b95ca3878527125c056caa7f43f45'
PREFIX_SHA = 'eff8a47c6621c3ce8db352010708d521f708cf56256db06500a543fc81066512'


def reconstruct(prefix):
    import numpy as np
    from schedule import ChunkSchedule
    from actions import physical_targets, controller_targets
    source = Path(prefix['source_trace'])
    assert frozen.sha(source) == prefix['source_trace_sha256']
    assert prefix['diagnostic_only'] and not prefix['executed']
    assert (prefix['seed'], prefix['speed'], prefix['mode'], prefix['execute']) == (30022, .125, 'async', 3)
    trace = [json.loads(x) for x in source.read_text().splitlines()]
    actions = [x for x in trace if x['event'] == 'action']
    requests = [x for x in trace if x['event'] == 'request']
    assert len(actions) == 37 and len(requests) == 13
    assert [x['step'] for x in actions] == list(range(1, 38))
    assert all(x['episode_seed'] == 30022 for x in trace)
    schedule = ChunkSchedule(10, 3, 2, 'async')
    hold = np.asarray(actions[0]['absolute_target'], dtype=np.float32)
    output = []
    for request in requests:
        for source_kind, target in schedule.cycle(physical_targets(request['raw_action_chunk']), hold):
            if target is not None:hold = np.asarray(target, dtype=np.float32)
            step = len(output) + 1
            row = {'step': step, 'request_id': request['request_id'], 'source': source_kind,
                   'absolute_target': hold.tolist(), 'env_action': controller_targets(hold)[None].tolist()}
            if step <= 37:
                original = actions[step - 1]
                assert original['source'] == source_kind and original['request_id'] == request['request_id']
                assert np.array_equal(hold, np.asarray(original['absolute_target'], dtype=np.float32))
                assert np.array_equal(np.asarray(row['env_action'], dtype=np.float32),
                                      np.asarray(original['env_action'], dtype=np.float32))
            output.append(row)
            if step == 38:break
        if len(output) == 38:break
    assert output == prefix['actions'], 'Replay prefix differs from frozen schedule reconstruction'
    return output


def initial_gate(current, reference, images, reference_dir, expected_sha):
    import numpy as np
    from pairing import load_png
    assert reference['initial_state_sha256'] == expected_sha, 'Reference differs from frozen prefix identity'
    encoded = json.dumps(current, sort_keys=True, allow_nan=False)
    assert hashlib.sha256(encoded.encode()).hexdigest() == reference['initial_state_sha256']
    assert current == reference['state'], 'Initial scene differs; no replay action permitted'
    for key, value in images.items():
        old = load_png(reference_dir / 'initial-images' / f'30022-{key}.png',
                       reference['state']['initial_images_sha256'][key])
        assert np.array_equal(value, old), 'Initial RGB differs; no replay action permitted'


def worker(output, prefix_path):
    assert frozen.sha(prefix_path) == PREFIX_SHA
    prefix = read(prefix_path);commands = reconstruct(prefix)
    assert frozen.sha(monitor.ROOT / 'scripts/pi05/diagnose_render.py') == HOOK_SHA
    ev = types.SimpleNamespace(**runpy.run_path(str(monitor.ROOT / 'scripts/pi05/evaluate.py'), run_name='prefix_replay'))
    from mani_skill.envs.sapien_env import BaseEnv
    from diagnose_render import Recorder, install_hooks
    rec = Recorder(output / 'state-phases.jsonl')
    old_step, old_sensor = install_hooks(BaseEnv, rec, ev.plain)
    directory = output / 'episodes/workers/episode_0000';directory.mkdir(parents=True)
    reference_dir = Path(prefix['source_trace']).parent
    reference = json.loads((reference_dir / 'initial-states.jsonl').read_text())
    assert reference['initial_state_sha256'] == prefix['initial_state_sha256']
    env = None
    try:
        ev.torch.set_num_threads(4)
        rec.read_value('allocated_gpu_uuid', lambda: str(ev.torch.cuda.get_device_properties(0).uuid), str)
        pci = ev.verify_gpu()
        pool = ev.resolve_background_pool('passing');assert len(pool) == 185
        dr = ev.build_randomization_config(ev.get_task('ConveyorAxleSeat-v0').env_cls, True);dr.speed_range = (.125, .125)
        env = ev.make_env('ConveyorAxleSeat-v0', 'panda_wristcam', 1, control_mode='pd_joint_pos',
                         randomization=dr, background_pool=pool, platform_style='box', early_fail=True)
        obs, _ = env.reset(seed=30022, options={'reconfigure': True});task = env.unwrapped
        assert task.backend.render_device.pci_string.lower() == pci and task.control_freq == 20
        prompt = str(getattr(task, 'episode_prompts', [task.prompt])[0])
        rec.emit('initial_images_read_before');images = ev.images_from_obs(obs);rec.emit('initial_images_read_after')
        rec.emit('initial_snapshot_read_before')
        initial = {'render_identity': ev.render_snapshot(task, obs),
                   'official_provenance': ev.plain(ev.dataclasses.asdict(ev.episode_provenance(task, 0, reset_index=0, reconfigure_index=0, prompt=prompt))),
                   'physics': ev.plain(task.get_state_dict()), 'prompt': prompt, 'background': ev.plain(task.background),
                   'belt_velocity': ev.plain([b.velocity for b in task._velocity_belts]),
                   'initial_images_sha256': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in images.items()}}
        rec.emit('initial_snapshot_read_after')
        (directory / 'initial-images').mkdir()
        for key, value in images.items():ev.Image.fromarray(value).save(directory / 'initial-images' / f'30022-{key}.png')
        atomic(directory / 'initial-states.jsonl', {'episode_seed': 30022, 'state': initial,
               'initial_state_sha256': hashlib.sha256(json.dumps(initial, sort_keys=True, allow_nan=False).encode()).hexdigest()})
        initial_gate(initial, reference, images, reference_dir, prefix['initial_state_sha256'])
        atomic(output / 'initial-gate.json', {'passed': True, 'initial_sha256': prefix['initial_state_sha256'],
                                             'pixels_exact': True, 'time': time.time()})
        with (directory / 'trace.jsonl').open('x', buffering=1) as trace:
            for row in commands:
                action = ev.torch.as_tensor(ev.np.asarray(row['env_action'], dtype=ev.np.float32), device=task.device)
                obs, reward, terminated, truncated, info = env.step(action)
                result = rec.read_value('step_result', lambda: {'success': info['success'],
                                       'terminated': terminated, 'truncated': truncated}, ev.plain)
                trace.write(json.dumps({**row, 'result': result}) + '\n');trace.flush();os.fsync(trace.fileno())
                if row['step'] < 38:
                    assert not any(result['terminated']) and not any(result['truncated']), 'Replay terminated before prefix end'
        atomic(directory / 'results.json', {'diagnostic_only': True, 'steps': 38, 'model_loaded': False,
               'original_first37_match': True, 'initial_gate': True, 'time': time.time()})
    finally:
        if env is not None:env.close()
        BaseEnv.step, BaseEnv._get_obs_sensor_data = old_step, old_sensor
        rec.stream.close()


def run(plan_path, expected_sha):
    assert frozen.sha(Path(__file__)) == expected_sha
    frozen.validate_plan(plan_path)
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_ARRAY_TASK_ID')
    output = plan_path.parent / 'diagnostic-prefix38' / os.environ['SLURM_JOB_ID'];output.mkdir(parents=True, exist_ok=False)
    prefix = plan_path.parent / 'diagnostic-seed30022/trace-prefix38.json'
    assert frozen.sha(prefix) == PREFIX_SHA
    commands = reconstruct(read(prefix));assert len(commands) == 38
    atomic(output / 'identity.json', {'diagnostic_only': True, 'model_loaded': False, 'prefix_sha256': frozen.sha(prefix),
           'source_sha256': expected_sha, 'state_hook_sha256': HOOK_SHA, 'plan_sha256': frozen.sha(plan_path),
           'node': os.uname().nodename, 'time': time.time()})
    env = dict(os.environ)
    env.update(MS_ASSET_DIR='/shared/public/' + os.environ['USER'] + '/SWEEP-Bench/assets/maniskill',
        XDG_CACHE_HOME='/shared/public/' + os.environ['USER'] + '/SWEEP-Bench/assets/cache',
        TORCH_HOME=str(Path.home() / '.cache/torch'), TMPDIR=str(monitor.ROOT / '.tmp'),
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', SWEEP_RECOVERY_DIAGNOSTICS=str(output / 'diagnostics'),
        PYTHONPATH=str(monitor.ROOT / 'scripts/pi05/recovery_diagnostics') + os.pathsep + str(monitor.ROOT))
    cancel = {'signal': None}
    def mark(sig, _):cancel['signal'] = sig
    signal.signal(signal.SIGTERM, mark);signal.signal(signal.SIGINT, mark)
    try:
        code = monitor.run_guarded([sys.executable, __file__, 'worker', '--output', str(output), '--prefix', str(prefix)],
                                  output, output / 'diagnostics', cancel, env=env, cwd=monitor.ROOT)
        status = 'complete' if code == 0 else 'command_failed'
    except monitor.Stalled as exc:
        code, status = 75, 'stalled';atomic(output / 'watchdog.json', {'error': str(exc)})
    except InterruptedError:
        code, status = 130, 'cancelled'
    atomic(output / 'exit.json', {'returncode': code, 'status': status, 'time': time.time()});return code


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('action', choices=['run', 'worker']);p.add_argument('--plan', type=Path)
    p.add_argument('--source-sha256');p.add_argument('--output', type=Path);p.add_argument('--prefix', type=Path)
    a = p.parse_args()
    if a.action == 'run':raise SystemExit(run(a.plan, a.source_sha256))
    worker(a.output, a.prefix)
