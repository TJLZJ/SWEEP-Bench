"""Small per-task ACT baseline on the original SWEEP-Bench parquet demonstrations.

Uses the benchmark-pinned LeRobot ACT implementation. This is an integration
baseline, not a reproduction of the paper's eight pretrained VLA/WAM models.
"""
import argparse
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from lerobot.common.policies.act.configuration_act import ACTConfig
from lerobot.common.policies.act.modeling_act import ACTPolicy
from lerobot.configs.types import FeatureType, PolicyFeature

REVISION = "15c180a50effe97f6a538da3e64197f936c64bab"
KEYS = {"exterior_image_1_left": "observation.images.exterior",
        "wrist_image_left": "observation.images.wrist"}


class Demonstrations(Dataset):
    def __init__(self, root, chunk_size):
        self.rows = []
        self.ends = []
        self.chunk_size = chunk_size
        provenance = [json.loads(s) for s in (root / "meta/bench_episode_provenance.jsonl").read_text().splitlines()]
        ids = [r["episode_index"] for r in provenance if r["gym_id"] == "ConveyorAxleSeat-v0"]
        assert len(ids) == 200, len(ids)
        for ep in ids:
            path = root / f"data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet"
            rows = pq.read_table(path).to_pylist()
            assert all(r["episode_index"] == ep for r in rows)
            end = len(self.rows) + len(rows)
            self.rows.extend(rows)
            self.ends.extend([end] * len(rows))
        self.episodes = ids
        self.states = np.asarray([r["joint_position"] + r["gripper_position"] for r in self.rows], dtype=np.float32)
        self.actions = np.asarray([r["actions"] for r in self.rows], dtype=np.float32)
        assert np.isfinite(self.states).all() and np.isfinite(self.actions).all()
        self.stats = {}
        for key, arr in (("observation.state", self.states), ("action", self.actions)):
            self.stats[key] = {"mean": torch.from_numpy(arr.mean(0)),
                               "std": torch.from_numpy(arr.std(0).clip(1e-6))}
        for key in KEYS.values():
            self.stats[key] = {"mean": torch.tensor([.485, .456, .406]).reshape(3,1,1),
                               "std": torch.tensor([.229, .224, .225]).reshape(3,1,1)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        indices = np.arange(i, i + self.chunk_size)
        padded = indices >= self.ends[i]
        indices = indices.clip(max=self.ends[i]-1)
        item = {"observation.state": torch.from_numpy(self.states[i]),
                "action": torch.from_numpy(self.actions[indices]),
                "action_is_pad": torch.from_numpy(padded)}
        for raw, key in KEYS.items():
            arr = np.array(Image.open(io.BytesIO(self.rows[i][raw]["bytes"])).convert("RGB"))
            assert arr.shape == (224,224,3)
            item[key] = torch.from_numpy(arr).permute(2,0,1).float()/255
        return item


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("/shared/data/SWEEP-Bench"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    ds = Demonstrations(a.data, 16)
    print(f"Loaded {len(ds.episodes)} episodes / {len(ds)} frames", flush=True)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=4,
                        pin_memory=True, persistent_workers=True)
    config = ACTConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (8,)),
                        **{key: PolicyFeature(FeatureType.VISUAL, (3,224,224)) for key in KEYS.values()}},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (8,))},
        chunk_size=16, n_action_steps=1, device="cuda", optimizer_lr=1e-4,
        optimizer_lr_backbone=1e-5,
    )
    policy = ACTPolicy(config, dataset_stats=ds.stats).cuda().train()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-4, weight_decay=1e-4)
    start = time.monotonic(); iterator = iter(loader); first = None; records = []
    with (a.output / "metrics.jsonl").open("w") as log:
        for step in range(1, a.steps+1):
            try: batch = next(iterator)
            except StopIteration:
                iterator = iter(loader); batch = next(iterator)
            batch = {k:v.cuda(non_blocking=True) for k,v in batch.items()}
            loss, metrics = policy(batch)
            if not torch.isfinite(loss): raise RuntimeError(f"Nonfinite loss at {step}")
            optimizer.zero_grad(set_to_none=True); loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            if not torch.isfinite(grad): raise RuntimeError(f"Nonfinite gradients at {step}")
            optimizer.step()
            if first is None: first = loss.item()
            if step == 1 or step % 50 == 0:
                row = {"step":step,"loss":loss.item(),**metrics,"elapsed_s":time.monotonic()-start}
                log.write(json.dumps(row)+"\n"); log.flush(); print(json.dumps(row), flush=True); records.append(row)
            if step % 500 == 0 or step == a.steps:
                policy.save_pretrained(a.output / f"checkpoint-{step}")
                torch.save({"step":step,"optimizer":optimizer.state_dict()},a.output/f"optimizer-{step}.pt")
    result = {"task":"ConveyorAxleSeat-v0", "dataset_revision":REVISION, "episodes":len(ds.episodes),
              "frames":len(ds), "steps":a.steps,"batch_size":a.batch_size,"seed":42,
              "first_loss":first,"last_loss":records[-1]["loss"],"elapsed_s":time.monotonic()-start,
              "checkpoint":str(a.output/f"checkpoint-{a.steps}"), "validation_kind":"short ACT integration baseline"}
    (a.output/"train_result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__ == "__main__": main()
