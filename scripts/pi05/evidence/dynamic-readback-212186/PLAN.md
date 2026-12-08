# Dynamic transport compatibility — preparation only

Target: second formal failure **211976_33**, seed **30028**, speed **0.125**, Async **E=10**. Frozen recorded trace supplies 58 returned commands and the precisely derived, originally unreturned command 59. This is an independent diagnostic; no formal worker, site-packages, policy weights, attempt budget or accepted result is changed. GPU submission needs a separate root scheduling decision after independent code/CPU review. No GPU job has been submitted for this plan.

## Two fresh processes

Both use the original evaluator environment constructor/reset/action path and `PYTHONHASHSEED=0`. `cuda_original` calls unchanged RenderCamera.get_picture. `cpu_owned_to_cuda` uses the reviewed 212155 candidate: native CPU texture → immediate owned C-order NumPy copy → dtype-preserving Torch → synchronous copy to original verified CUDA device. Both use the actual incoming texture order, original shader transformations and existing renderer synchronization. The candidate is installed before make_env; known RenderCamera.name values identify cameras without needing a fully constructed task/sensor registry. Unknown UID/texture/backend/version refuses, no fallback. Both class methods restore even if construction/reset/steps/close throw.

Binding uses exact whole source SHA plus dedented method SHA. Construction may involve an early observation: capture/read events from this phase are retained and compared. Every phase must contain exactly the five cameras once. Five UIDs, camera dimensions/shaders/config, requested rgb/depth flags and actual transformed tensor dtype/shape/stride/device are bound. Constructor state is not relabelled as seeded initial state.

## Observations and state

After original reset30028, exact saved state and both original PNGs must match before any action. Record frame0, then once after each successful env.step return (59 more): all `get_state_dict()` fields as typed recursive JSON with array dtype/shape/stride/bit hash, plus the actual already-returned five-camera RGB and depth tensors as owned numeric arrays. One uncompressed NPZ per frame stores all numeric state leaves and all ten RGBD arrays; readers require `allow_pickle=False`, exact key sets and file SHA. Signed zero, NaN/Inf masks and payload bytes are preserved. Full state means this API's registered actor/articulation fields, not hidden native solver/contact/RNG internals.

No added capture, get_obs, raw texture read, physics step or shader setting occurs. Full snapshots happen **after** the original post-step success/done and policy fixed-camera RGB reads, before the next original request/action. These added GPU→CPU state/RGBD copies and disk IO change synchronization/timing. Wall latency is not comparable. Predicted total paired numeric payload is about130MB; runtime size is recorded rather than assumed.

Original loop accesses remain: initial RGB/proprio hold; request inputs at steps0/10/20/30/40/50 (both images, proprio, PNG encoding); each original action; success/done; each returned step's fixed-camera RGB. Only original request0 has RGB hashes. Requests1–5 have genuine null hashes and are explicitly **unknown**. A/B mutual full RGBD/state equality is separate from original coverage1/6. Original proprio, noninitial RGB history, done flags and policy execution pressure were not recorded/reconstructed. Original first58 success flags are false; step59 outcome is newly observed. The failed original process never returned59.

## Acceptance / failure

Require both fresh workers exit0 and cleanup complete, same allocated UUID/PCI/CUDA ordinal and hash seed, exact 59 commands/results, 60 typed-state/full-RGBD snapshots, paired camera/texture call order, and exact six A/B request inputs. Require all file SHA/NPZ payload metadata and bytes to agree, with no known original RGB mismatch. Missing image/state/step/call, timeout, crash, close error, cancel or source drift cannot pass. A result.json written before a close failure is not sufficient: supervisor code must also be0.

Interpretation on passing: **fixed-trajectory transport compatibility with limited original coverage**. Neither arm includes the original model input history or model residency. Passing cannot prove native reliability, identify the original hang, repair it, authorize a third formal attempt, or estimate policy success rate.

Frozen previous watchdog manages only its own child process tree: startup1800s, no genuine progress300s, absolute worker2400s. It requests Python stacks on failure, then TERM/KILL/reaps verified owned processes. The inherited helper has no guaranteed post-signal dump grace, so a complete Python stack is not promised. This experiment disables native SIGSTOP/GDB capture; cancellation stops starting another arm. No GPU launcher is included at this stage.

## CPU coverage

`CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0 PYTHONPATH=repo/scripts/pi05 TMPDIR=$PWD repo/.venv/bin/python -m unittest test_frames test_worker_path test_boundaries -v`

Actual worker-loop test uses real source-bound SDK get_obs/shader AST, actual trace/PNG inputs, actual candidate owning-copy/Torch CPU transport, actual NPZ writer/reader/collector. Native camera, allocation/source gates and CUDA device verification are replaced only in the test. Native rendering is not tested. Both arms execute59 steps/60 samples at real224/128 image shapes. Failure cases include constructor error/unknown camera, reset error/missing key, wrong initial PNG with0steps, step error/missing returned key, NPZ write error and close error; overlay restoration is asserted. Additional tests preserve nonfinite/signed-zero bits and reject tampering/metadata drift, and run real own-process cancellation/timeout/reaping on Linux.
