"""Build/reset/step/render all official dynamic tasks and sample each room style.

This checks installation readiness, not policy success. Each case runs in a
fresh process to isolate native renderer state and report every failure.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def case(task, style, index, image_dir=None):
    import numpy as np
    from PIL import Image
    import sapien
    import torch
    from sweep_bench.evaluation import make_env
    from sweep_bench.tasks.registry import build_randomization_config, get_task

    torch.set_num_threads(4)
    uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"], text=True)
    pci_raw = [line.split(",")[1].strip() for line in devices.splitlines()
               if line.split(",")[0].strip().removeprefix("GPU-") == uuid]
    assert len(pci_raw) == 1
    domain, bus, function = pci_raw[0].lower().split(":")
    pci = f"{domain[-4:]}:{bus}:{function}"
    assert sapien.Device("cuda:0").pci_string.lower() == pci
    os.environ["SWEEP_RENDER_DEVICE"] = "cuda:0"
    randomization = build_randomization_config(get_task(task).env_cls, True)
    env = make_env(task, "panda_wristcam", 1, control_mode="pd_joint_pos",
                   randomization=randomization, scene_style=style, scene_idx=index,
                   platform_style="table")
    try:
        obs, info = env.reset(seed=1234)
        assert env.unwrapped.backend.render_device.pci_string.lower() == pci
        q = obs["agent"]["qpos"]
        action = torch.cat([q[:, :7], (2*q[:, 7:8]/.04-1).clamp(-1, 1)], dim=1)
        obs, reward, terminated, truncated, info = env.step(action)
        images = {key: list(value["rgb"].shape) for key, value in obs["sensor_data"].items()}
        assert images and "wrist_camera" in images
        stats = {}
        saved = {}
        required = {"head_camera", "side_camera_plus_y", "side_camera_minus_y", "wrist_camera"}
        assert required <= set(images), set(images)
        for name, value in obs["sensor_data"].items():
            rgb = value["rgb"][0].cpu().numpy()
            pixels = rgb.astype(np.float32)
            assert np.isfinite(pixels).all(), name
            spatial_std = float(pixels.reshape(-1, 3).std(axis=0).mean())
            stats[name] = {"min": int(rgb.min()), "max": int(rgb.max()),
                           "std": float(pixels.std()), "spatial_std": spatial_std}
            # Per-channel spatial variation also rejects a uniform colored frame.
            # The four required views are exactly those consumed by the ACT adapter.
            if name in required:
                assert spatial_std > 2.0, (name, stats[name])
            if image_dir is not None and name in required:
                image_dir.mkdir(parents=True, exist_ok=True)
                path = image_dir / f"{name}.png"
                Image.fromarray(rgb.astype(np.uint8)).save(path)
                saved[name] = str(path)
        return {"ok": True, "task": task, "style": style, "index": index,
                "render_pci": pci, "images": images, "rgb_statistics": stats,
                "saved_images": saved, "success_at_one_step": bool(info["success"][0])}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task")
    parser.add_argument("--style", default="table")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.task:
        image_dir = (args.output.parent / f"{args.task}-{args.style}-{args.index}-images"
                     if args.style != "table" or args.task == "ConveyorAxleSeat-v0" else None)
        result = case(args.task, args.style, args.index, image_dir)
        args.output.write_text(json.dumps(result, indent=2))
        return
    import sweep_bench
    from sweep_bench.tasks.registry import all_tasks
    from sweep_bench.tasks.conveyor_base.placements import passing_backgrounds

    tasks = sorted(key for key, value in all_tasks().items() if not value.static)
    assert len(tasks) == 80, len(tasks)
    cases = [("ConveyorAxleSeat-v0", "table", 0)]
    for style in ("replicacad", "ai2thor", "robocasa"):
        index = next(index for candidate, index in passing_backgrounds() if candidate == style)
        cases.append(("ConveyorAxleSeat-v0", style, index))
    cases += [(task, "table", 0) for task in tasks if task != "ConveyorAxleSeat-v0"]
    results = []
    for task, style, index in cases:
        tag = f"{task}-{style}-{index}"
        output = args.output.parent / "cases" / f"{tag}.json"
        output.parent.mkdir(exist_ok=True)
        start = time.monotonic()
        with output.with_suffix(".log").open("w") as log:
            try:
                completed = subprocess.run([
                    sys.executable, __file__, "--task", task, "--style", style,
                    "--index", str(index), "--output", str(output),
                ], stdout=log, stderr=subprocess.STDOUT, timeout=240)
                status = completed.returncode
            except subprocess.TimeoutExpired:
                status = "timeout"
        result = json.loads(output.read_text()) if status == 0 and output.exists() else {
            "ok": False, "task": task, "style": style, "index": index, "exit": status,
            "log": str(output.with_suffix(".log")),
        }
        result["seconds"] = time.monotonic() - start
        results.append(result)
        summary = {"kind": "installation smoke test, not policy evaluation",
                   "required_camera_spatial_std_gt": 2.0,
                   "asset_maintenance": os.environ.get("SWEEP_ASSET_MAINTENANCE") == "1",
                   "allow_partial_catalog": os.environ.get("SWEEP_ALLOW_PARTIAL_OBJECT_CACHE") == "1",
                   "total": len(cases), "attempted": len(results),
                   "passed": sum(row["ok"] for row in results), "results": results}
        args.output.write_text(json.dumps(summary, indent=2))
        print(f"{len(results)}/{len(cases)} {tag}: {result['ok']}", flush=True)
    if not all(row["ok"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
