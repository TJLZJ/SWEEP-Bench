"""Evaluate the ACT checkpoint through the official task and success evaluator."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import sapien
import torch
from lerobot.common.policies.act.modeling_act import ACTPolicy

from sweep_bench.data.frame_builder import SENSOR_COMPOSITE_LAYOUT, build_sensor_composite, resize_rgb_to_schema
from sweep_bench.evaluation import evaluate
from sweep_bench.tasks.registry import build_randomization_config, get_task


class ACTAdapter:
    def __init__(self, path):
        self.model = ACTPolicy.from_pretrained(path).cuda().eval()
        self.calls = 0

    def reset(self, env_idx=None):
        self.model.reset()

    @torch.inference_mode()
    def predict(self, obs):
        sensors = obs["sensor_data"]
        raw = {uid:sensors[uid]["rgb"][0].cpu().numpy().astype(np.uint8)
               for row in SENSOR_COMPOSITE_LAYOUT for uid in row}
        exterior = build_sensor_composite(raw,224,224)
        wrist = resize_rgb_to_schema(sensors["wrist_camera"]["rgb"][0].cpu().numpy().astype(np.uint8),224,224)
        q = obs["agent"]["qpos"][0]
        state = torch.cat([q[:7], (q[7:8]/.04)]).float()
        batch = {"observation.state":state[None].cuda()}
        for name, img in (("exterior",exterior),("wrist",wrist)):
            batch[f"observation.images.{name}"] = torch.from_numpy(img.copy()).permute(2,0,1)[None].cuda().float()/255
        action = self.model.select_action(batch)
        assert action.shape == (1,8) and torch.isfinite(action).all()
        lo = torch.tensor([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973],device="cuda")
        hi = torch.tensor([2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973],device="cuda")
        action[:,:7] = action[:,:7].clamp(lo,hi)
        action[:,7] = (2*action[:,7]-1).clamp(-1,1)
        self.calls += 1
        return action


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--speeds", type=float, nargs="+", default=[.1,.25,.4])
    a = p.parse_args()
    torch.set_num_threads(4)
    # Vulkan enumeration is independent of Slurm's CUDA_VISIBLE_DEVICES ordering.
    uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"], text=True)
    assigned = [line.split(",")[1].strip() for line in devices.splitlines()
                if line.split(",")[0].strip().removeprefix("GPU-") == uuid]
    assert len(assigned) == 1, (uuid, assigned)
    domain, bus, function = assigned[0].lower().split(":")
    pci = f"{domain[-4:]}:{bus}:{function}"
    # This ManiSkill release's parser accepts cuda:N but cannot split PCI strings.
    # Verify SAPIEN's logical CUDA selection by PCI before constructing any scene.
    selected = sapien.Device("cuda:0")
    assert selected.pci_string.lower() == pci, (selected.pci_string,pci)
    os.environ["SWEEP_RENDER_DEVICE"] = "cuda:0"
    print(json.dumps({"cuda_uuid":uuid,"render_pci":pci,"cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES")}),flush=True)

    def check_device(policy, env):
        actual = env.unwrapped.backend.render_device.pci_string.lower()
        assert actual == pci, (actual,pci)

    task = "ConveyorAxleSeat-v0"
    policy = ACTAdapter(a.checkpoint)
    results = {}
    for speed in a.speeds:
        randomization = build_randomization_config(get_task(task).env_cls, True)
        randomization.speed_range = (speed,speed)
        result = evaluate(policy,task,"panda_wristcam",num_envs=1,num_episodes=a.episodes,
                          exec_mode="sync",control_mode="pd_joint_pos",randomization=randomization,
                          scene_style="table",platform_style="table",seed=1000,
                          on_episode_start=check_device)
        results[str(speed)] = result
        print(json.dumps({"speed":speed,**result}),flush=True)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps({"task":task,"checkpoint":a.checkpoint,"policy_calls":policy.calls,
            "protocol":"official task physics and success criteria; table background subset; all task randomization enabled",
            "seed":1000,"results":results},indent=2))


if __name__ == "__main__": main()
