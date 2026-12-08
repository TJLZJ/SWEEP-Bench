"""Isolated CPU staging readback candidate and strict same-frame comparisons.

No simulator import, patch installation, GPU creation, or mutation at import.
"""
from contextlib import contextmanager
import hashlib


def require(value, message):
    if not value:
        raise ValueError(message)


def owning_array(raw):
    import numpy as np
    require(isinstance(raw, np.ndarray), 'Native CPU image must be ndarray')
    require(raw.dtype.kind in 'buif' and raw.dtype.isnative, 'Unsupported image dtype')
    owned = np.array(raw, copy=True, order='C', subok=False)
    require(owned.flags.owndata and owned.flags.c_contiguous, 'Image copy does not own contiguous storage')
    require(owned.dtype == raw.dtype and owned.shape == raw.shape, 'Copy changed image representation')
    return owned


def owned_to_tensor(owned, device):
    import torch
    require(owned.flags.owndata and owned.flags.c_contiguous, 'Tensor input must own contiguous storage')
    tensor = torch.from_numpy(owned)  # unsupported dtype must raise, never cast
    result = tensor.to(device=device, non_blocking=False)
    require(result.dtype == tensor.dtype and tuple(result.shape) == owned.shape, 'Tensor conversion drift')
    require(result.device == torch.device(device), 'Tensor target device drift')
    return result


def owned_tensor(raw, device):
    return owned_to_tensor(owning_array(raw), device)

def check_camera(camera, device, pci, renderer_version, names, expected_names):
    import torch
    require(renderer_version == '3.0', 'Unknown SAPIEN render system')
    require(not camera.scene.gpu_sim_enabled and not camera.scene.parallel_in_single_scene, 'Only CPU single-scene branch supported')
    require(camera.scene.backend.sim_backend == 'physx_cpu', 'Unknown physics backend')
    require(camera.scene.backend.render_backend == 'sapien_cuda', 'Unknown render backend')
    require(len(camera._render_cameras) == 1, 'Only one native camera supported')
    require(camera.scene.backend.render_device.is_cuda(), 'Non-CUDA render device')
    require(camera.scene.backend.render_device.pci_string.lower() == pci.lower(), 'Render PCI mismatch')
    target = torch.device(device)
    require(target.type == 'cuda' and target.index == 0, 'Only verified allocated CUDA ordinal 0 supported')
    values = [names] if isinstance(names, str) else list(names)
    require(values and len(set(values)) == len(values), 'Empty or duplicate texture request')
    require(tuple(values) == tuple(expected_names), 'Texture order/set drift')
    return values


def cpu_readback(camera, names, *, device, pci, renderer_version, expected_names, event=lambda *args: None):
    values = check_camera(camera, device, pci, renderer_version, names, expected_names)
    result = []
    for name in values:
        event('cpu_get_picture', 'enter', name)
        owned = owning_array(camera._render_cameras[0].get_picture(name))
        event('cpu_get_picture', 'returned', name)
        result.append(owned_to_tensor(owned, device)[None, ...])
        event('cpu_owned_to_cuda', 'returned', name)
    return result


@contextmanager
def replace_method(owner, name, replacement, expected_original):
    require(getattr(owner, name) is expected_original, 'Method changed before isolated patch')
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, expected_original)


def tensor_record(value):
    import torch
    import numpy as np
    require(isinstance(value, torch.Tensor) and value.layout == torch.strided, 'Unexpected tensor layout')
    arr = value.detach().cpu().numpy()
    meta = {'shape': list(value.shape), 'dtype': str(value.dtype), 'stride': list(value.stride()),
            'device': str(value.device), 'layout': str(value.layout)}
    nonfinite = {}
    if arr.dtype.kind == 'f':
        for name, fn in [('nan', np.isnan), ('positive_inf', np.isposinf), ('negative_inf', np.isneginf)]:
            mask = fn(arr)
            nonfinite[name] = {'count': int(mask.sum()), 'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest()}
    return {'metadata': meta, 'nonfinite': nonfinite,
            'data_sha256': hashlib.sha256(arr.tobytes(order='C')).hexdigest()}, arr.copy(order='C')


def compare_tensors(left, right):
    a, av = tensor_record(left)
    b, bv = tensor_record(right)
    # Exact bits includes signed zero and NaN payloads; no tolerance/fallback.
    result = {'original': a, 'candidate': b,
              'metadata_equal': a['metadata'] == b['metadata'],
              'nonfinite_equal': a['nonfinite'] == b['nonfinite'],
              'bytes_equal': av.dtype == bv.dtype and av.shape == bv.shape and av.tobytes() == bv.tobytes()}
    result['passed'] = all(result[k] for k in ('metadata_equal', 'nonfinite_equal', 'bytes_equal'))
    return result


def compare_camera(sensor, camera_class, original, flags, device, pci, renderer_version, expected_textures, event):
    """Read one already-captured frame twice. No capture, env.step or policy."""
    calls = []
    def baseline(camera, names):
        require(camera is sensor.camera, 'Unexpected camera during baseline')
        values = [names] if isinstance(names, str) else list(names)
        require(set(values) == set(expected_textures) and len(values) == len(expected_textures), 'Actual texture coverage drift')
        check_camera(camera, device, pci, renderer_version, values, values)
        calls.append(values)
        event('cuda_get_picture', 'enter', values)
        result = original(camera, names)
        event('cuda_get_picture', 'returned', values)
        return result
    with replace_method(camera_class, 'get_picture', baseline, original):
        before = sensor.get_obs(**flags, apply_texture_transforms=False)
    require(len(calls) == 1 and set(before) == set(expected_textures), 'Expected exactly one raw texture read')
    order = calls[0]
    candidate_calls = []
    def candidate(camera, names):
        require(camera is sensor.camera, 'Unexpected camera during candidate')
        candidate_calls.append(list(names) if not isinstance(names, str) else [names])
        return cpu_readback(camera, names, device=device, pci=pci, renderer_version=renderer_version,
                            expected_names=order, event=event)
    with replace_method(camera_class, 'get_picture', candidate, original):
        after = sensor.get_obs(**flags, apply_texture_transforms=False)
    require(candidate_calls == [order] and set(after) == set(before), 'Candidate coverage drift')
    raw = {name: compare_tensors(before[name], after[name]) for name in order}
    transformed = {}
    for name in order:
        transform = sensor.config.shader_config.texture_transforms[name]
        a, b = transform(before[name]), transform(after[name])
        require(set(a) == set(b), 'Transformed modality coverage drift')
        transformed[name] = {key: compare_tensors(a[key], b[key]) for key in a}
    return {'texture_order': order, 'raw': raw, 'transformed': transformed,
            'passed': all(x['passed'] for x in raw.values()) and all(x['passed'] for v in transformed.values() for x in v.values())}
