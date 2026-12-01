# SWEEP-Bench on 4090-40ka

Read `/shared/README.md` before running anything. It is authoritative.

- Upstream: https://github.com/Damin3927/SWEEP-Bench
- Upstream commit: `e88094597d32fc8ff3714fc74b84c5e9d84d34ef`.
- Project: `/shared/home/jianzhongchen/Projects/SWEEP-Bench`, local branch `jzc-dev`.
- Public demonstrations: https://huggingface.co/datasets/Damin3927/SWEEP-Bench
- Dataset revision: `15c180a50effe97f6a538da3e64197f936c64bab`.
- Dataset target: `/shared/data/SWEEP-Bench`; normal HF shared-cache downloads, then hardlinks.
- Exact revision inventory: 16,008 files, 145,361,866,607 bytes, including 16,000 episode parquet files.
- Training data: 80 tasks, 200 successful demonstrations per task, 1,259,153 frames, 20 Hz.
- The 387 language instructions are not 387 separate benchmark task families.

## Environment

Python 3.12.14 with `uv`, torch 2.11.0+cu126, torchvision 0.26.0+cu126,
torchcodec 0.11.1, ManiSkill 3.0.0b22 and SAPIEN 3.0.3. The installed freeze is written to
`installed-requirements.txt` after installation. Separate source archives preserve the
upstream-pinned dependencies when the cluster's git HTTPS fetch fails:

- OpenPI client: `650c5b0283a49c42784fb5055a0507da2c6d347d`, `packages/openpi-client`.
- LeRobot: `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`, including its ACT implementation.

The source archives are extracted under `third_party/` and installed editable.
No shared `site-packages` files are modified. No large outputs are written under home.
Temporary files are in the project's `.tmp`; `TMPDIR` is set accordingly. Use `cdu`, not `du`.

Installation used the upstream package pins. Because `uv sync --extra data` could not fetch
the pinned OpenPI git commit over the cluster connection, the equivalent local source
packages were installed with `uv pip`, followed by editable `sweep-bench --no-deps`.
The standard global UV cache and hardlink mode remain unchanged.
NumPy is pinned to the upstream lock's 2.4.4. The editable OpenPI client's NumPy
requirement is changed from `>=1.22.4,<2.0.0` to `>=2,<3`, matching SWEEP's
explicit NumPy 2 override. This metadata-only source change avoids a false
dependency conflict; `uv pip check` passes for all 197 installed packages.

## Data and assets

The full public dataset download completed in tmux session `sweep-data`. Its log is
`install-logs/dataset-download-all.log`. A successful full download creates
`install-logs/dataset-download-complete.txt`; absence means the dataset is incomplete.
The download uses a fixed revision and the normal global HF cache, never `--local-dir`.
After completion, `cp -rlnL` exposes the files under `/shared/data/SWEEP-Bench`.

Public anonymous downloads through `hf-mirror.com` use `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`
and unset explicit token variables. No HF cache location is changed. A test download
of `data/chunk-015/episode_015999.parquet` matched the original HF LFS SHA256
`246519f146cdba6491fe44f06db95ba62480db0a08f50a91f971c8bfe6c400ed` exactly.
The full pinned file inventory is saved in `.tmp/hf-files.json` for final auditing.
The completed audit at `/shared/public/jianzhongchen/SWEEP-Bench/dataset-audit.json`
checks every file's size against this inventory: no missing or wrong-size files,
16,000 episodes and exactly 200 episodes for each of the 80 task families.

All 39 official table materials were fetched from their original Poly Haven / ambientCG
URLs and individually checked against the upstream SHA256 manifest. They are stored in
`/shared/public/jianzhongchen/SWEEP-Bench/assets/cache/sweep_bench/table_materials`.
`XDG_CACHE_HOME` selects this public cache. `TORCH_HOME` remains `$HOME/.cache/torch`
so the verified official ResNet18 weights can be shared between this user's projects.

Downloads run on dev in tmux; mesh processing runs through `scripts/cluster_assets.sbatch`
(CPU only, 8 CPUs / 64 GB / 12 hours). Fixed HF revisions use the normal shared
cache. ReplicaCAD is hardlinked; YCB / AI2THOR / RoboCasa archives are extracted
into `assets/maniskill/data`. Revisions and provenance are recorded by
`scripts/cluster_assets.py`:

| Asset | Official HF repository | Revision |
|---|---|---|
| YCB | haosulab/ManiSkill2 | a1988e0918a9a1f2a9cb46ad7984efc3d422ac63 |
| ReplicaCAD | haosulab/ReplicaCAD | 88bdca74dd4ec1f8c994904f7985392fc3f2b4c4 |
| AI2THOR | haosulab/AI2THOR | 1a173d5de042aaad8f1af09d4d2bc2ce4004b28a |
| RoboCasa | haosulab/RoboCasa | 8765d4ada3eb7a95a1544044dbdd572a050fefb8 |

ReplicaCAD's full 872-file inventory is independently checked against the fixed
HF revision. An earlier snapshot call returned 598 files after mirror rate limits;
the independent audit detected and repaired the 274 missing files. Every archive
is checked against its official HF LFS SHA256, in addition to ZIP extraction CRC.

GSO uses the official Fuel GoogleResearch source, with the captured 1,033-model
inventory and per-model versions in `cluster-fuel-inventory.json` in the asset cache.
Poly Haven fetches all original models needed by the published passing ids and
their split parents: 144 models, 749 files, 279,732,311 bytes. Every file's MD5 and
size is checked against its official Poly Haven API metadata. New unrelated assets
that are absent from the published catalog are not needed for these 80 tasks.

The pure-download wrappers use curl transport because Python TLS repeatedly failed
on the personal proxy. They preserve upstream URLs, allowed redirect hosts, raw
contents, version selection, extraction and mesh importer semantics. Only one
process writes the shared mesh manifest at a time. Independent YCB / RoboCasa and
Poly Haven imports can finish while GSO transfers. Split, role reclassification
and collision re-hulling subsequently follow upstream instructions. The upstream
`auto` collision default uses convex hulls when CoACD is absent.

For the large AI2THOR archive, the legacy official `huggingface-hub==0.35.3` /
`hf-transfer==0.1.9` backend is used read-only from the existing ReflexBench ACT
environment, via anonymous hf-mirror and the default multi-outlet proxy. Only one
downloader may own this blob. The normal HF API manages all cache files; there is
no manual cache insertion, cache relocation, or site-packages modification.

Download entry points: `cluster_room_download.sh`, `cluster_ai2thor_transfer.sh`,
`cluster_gso_download.sh`, and `cluster_polyhaven_download.sh`. Logs and completion
markers are in `install-logs/`. Inspect logs and provenance before restarting a
completed stage. An active job or completion marker alone is not proof of readiness:
use the manifest coverage audit and environment smoke test described below.

## ACT validation protocol

This is a short ACT integration baseline, not a reproduction of the paper's eight
pretrained VLA/WAM results. It uses the official procedural `ConveyorAxleSeat-v0`
task and all 200 released demonstrations. The task physics, geometry, controller,
randomization and official success criterion are unchanged.

- Inputs: original 224x224 exterior composite, wrist RGB, 7 arm joints plus gripper.
- Actions: 7 absolute target joints plus gripper command, at 20 Hz.
- ACT: ResNet18 pretrained on ImageNet, chunk 16, execution horizon 1, default
  512-wide Transformer and VAE; AdamW 1e-4, backbone 1e-5, batch 32, seed 42.
- Initial run: 2,000 optimization steps; checkpoints every 500 steps.
- Evaluation: official `sweep_bench.evaluation.evaluate`, fresh resets at seed 1000,
  speeds 0.10 / 0.25 / 0.40 m/s, 3 episodes per speed, synchronous inference.
- Scope: official table-background subset with all table material and task randomization.
  The 185-background full paper protocol and all 80 task-speed sweeps are not implied.
  Other mesh tasks and room backgrounds require their external assets before evaluation.

Long jobs use Slurm with explicit resources; do not run training on dev or SSH to compute nodes.
The provided job requests one GPU, 8 CPU threads, 32 GB RAM and two hours. No other user's
jobs or GPUs are interrupted. Only one SWEEP GPU job should run at once.

```bash
cd ~/Projects/SWEEP-Bench
sbatch scripts/cluster_act.sbatch train \
  --output /shared/public/$USER/SWEEP-Bench/act/axle-seat-v1 --steps 2000
sbatch scripts/cluster_act.sbatch eval \
  --checkpoint /shared/public/$USER/SWEEP-Bench/act/axle-seat-v1/checkpoint-2000 \
  --output /shared/public/$USER/SWEEP-Bench/evaluation/axle-seat-v1.json
```

Training writes `metrics.jsonl`, `train_result.json`, ACT weights and optimizer states.
Evaluation writes per-episode success, steps, actual belt speeds and aggregate rates.
Only completed JSON results together with successful Slurm exit status count as validation.

## Observed results (2026-12-01)

- Training job `149942`: COMPLETED, exit 0:0; 2,000 steps using all 200 AxleSeat
  demonstrations (14,192 frames), 107.91 seconds for the optimization loop.
  Total loss 101.4400 on step 1 and 0.12349 on step 2,000 (L1 0.09468).
- Checkpoint: `/shared/public/jianzhongchen/SWEEP-Bench/act/axle-seat-v1/checkpoint-2000`.
  `model.safetensors` SHA256: `3ad39ebf1356fe34b33cf850d9a08ab1e2cd0f5e99148fb8377cd4f2d75ad3af`.
- Evaluation job `149959`: COMPLETED, exit 0:0; freshly loaded checkpoint,
  1,474 policy calls, about 14 ms mean inference per call.
- Success: 0/3 at 0.10 m/s, 1/3 at 0.25 m/s, 0/3 at 0.40 m/s; total 1/9
  (11.1%). This is a small integration test, not a converged or full benchmark score.
- Per-episode record: `/shared/public/jianzhongchen/SWEEP-Bench/evaluation/axle-seat-v1.json`.

The evaluation resolves torch's allocated GPU UUID to a PCI address, checks that
SAPIEN's `cuda:0` maps to that same PCI device before scene construction, and
asserts it again at every episode. `SWEEP_RENDER_DEVICE=cuda:0` is forwarded to
ManiSkill through the small `make_env` bridge. Explicit `pci:...` strings are not
accepted by this ManiSkill backend parser; the earlier diagnostic job 149953
failed before rollout and is not included in results.

## Full environment validation

`cluster_revet.sbatch` runs the upstream physics checks required after geometry
postprocessing. Its GPU selection bridge verifies SAPIEN's PCI address against
the Slurm-allocated CUDA device before scene construction. A change in the set
of published passing objects stops the script for investigation; it does not
silently remove difficult objects from the benchmark.

`cluster_env_smoke.sbatch --output /shared/public/$USER/SWEEP-Bench/environment/smoke.json`
builds, resets, steps and renders each of the 80 dynamic tasks and one example
from each of the three room-background sources. Each case has its own log and
JSON result. This checks installation readiness, not policy success, and does not
claim exhaustive verification of all 185 backgrounds (90 ReplicaCAD, 84 RoboCasa,
10 AI2THOR and the table).

Final result: job `150170` completed with exit 0:0, 83/83 cases passed. All four
policy camera views require per-channel spatial standard deviation >2; the
minimum across the 332 checked views was 23.8949. Sixteen saved images (four
views each for table / ReplicaCAD / AI2THOR / RoboCasa) were visually inspected
and had coherent geometry without blank frames. Their SHA256 digests are in
`validation/visual-inspection.json`; local PNGs are under `validation/images/`.

Asset re-vetting job `150151` completed with exit 0:0: 169 checks, 166 pass and
three previously rejected objects still rejected. The original 1,618 passing
ids remain unchanged, all 1,618 are buildable, and pending_revet is empty.
`validation/installation-audit.json` records the final independent audit.
`uv pip check` confirms all 197 installed packages are compatible.

Two minimal maintenance compatibility fixes were necessary. Automatic task
registration in package initialization otherwise prevents the vetter from
loading while objects are pending. `SWEEP_ASSET_MAINTENANCE=1` disables that
registration only inside asset maintenance commands; normal task smoke tests
explicitly unset it and the partial-catalog flag. Also, `_VetEnv` supplies its
single candidate as the primary object for base observation/progress bookkeeping.
The seven tool candidates remain unregistered as belt riders, keep zero belt
speed, and undergo the unchanged settling criteria. This fixes their previous
"no primary rider" exception without changing physics, thresholds, task code,
published pass membership, or manually clearing any pending verdict.
