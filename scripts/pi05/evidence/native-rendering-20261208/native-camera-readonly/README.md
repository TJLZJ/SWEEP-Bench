# Native camera readback: independent read-only findings

The six explicit DeviceLost cases (194482 indices 21, 42, 73, 79, 89, 109) all end
with `vk::Device::waitForFences: ErrorDeviceLost`. In the tagged SAPIEN 3.0.3
implementation, CUDA image retrieval waits for rendering, copies the image to a
buffer, then waits on the copy-submission fence before obtaining the CUDA pointer.
This narrows those observed errors to that native path, while an earlier GPU
operation could have caused device loss. The eleven watchdog hangs inspected at
this snapshot only identify Python's chained `get_picture_cuda().torch()` line;
native stacks or subcall markers are still needed to separate its components.

| Fixed source | Relevant observation |
|---|---|
| [SAPIEN 3.0.3 camera](https://github.com/haosulab/SAPIEN/blob/731622eac5b140b320076c8a1b6eb4b553c3ccd4/src/sapien_renderer/camera_component.cpp#L113) | Timeline render wait at 113–121; image copy/CUDA retrieval at 146–177. |
| [Pinned renderer queue](https://github.com/haosulab/sapien-vulkan-2/blob/2ad24e1e96d88d3dd00fb1a7821ffcef42ab1ed9/src/core/queue.cpp#L65) | Copy submission waits indefinitely on a fence. |
| [Pinned renderer buffer](https://github.com/haosulab/sapien-vulkan-2/blob/2ad24e1e96d88d3dd00fb1a7821ffcef42ab1ed9/src/core/buffer.cpp#L217) | An author FIXME notes omitted external queue-family ownership transfer. It is an interoperability risk, not an established cause. |
| [SAPIEN issue 290](https://github.com/haosulab/SAPIEN/issues/290) | Similar H100 CUDA-readback hang, closed as host-specific without a public fix; not proof of the cause on these 4090s. |

Installed metadata is SAPIEN 3.0.3 / ManiSkill 3.0.0b22. The inspected master
`788fd0afb009ad48558ff1e51243cb92a1573c73` and dev
`ac81a9188b94ad99a3d6b599dce09e5e3374bfbb` camera implementations are byte-identical
to 3.0.3. Dev's vendored buffer/queue also match the pinned renderer. No verified
drop-in upstream fix was found. This source correspondence does not prove that
the installed native wheel was independently rebuilt from those exact bytes.

Existing synchronization was found after sensor reads and after conveyor UV
writes. Adding synchronization after a hung read cannot release its earlier
wait. Device UUID/PCI binding is checked; each episode uses a fresh simulator
process, while the policy server persists. AI2THOR here supplies GLB assets,
with no separate Unity service or discovered background-mutation thread.

One additional reproducibility limit is texture ordering: ManiSkill camera code
deduplicates texture names with `set`, so fresh interpreters can use different
readback order. Equal seeds, initial pixels and actions do not establish equal
GPU submission order. RGBD also reads depth even though the policy consumes RGB.

The original 38-action pure replay and idle-model A/B both passed. Proposed next
diagnostics would first preserve and mark actual camera/texture order and separate
native reads from tensor conversion, then obtain an allowed native backtrace on
a reproduced hang. Splitting the chained expression must be checked for accidental
temporary-object lifetime changes. A CPU-readback comparison could follow a useful
failing replay, with strict image checks; it would remain separate from formal
evaluation and could require a new protocol identity for any later formal change.
No new GPU probe, upgrade, formal-worker edit or retry was performed in this review.

`evidence-manifest.json` binds exact original logs and source references;
`upstream-versions.json` / `upstream-comparison.json` freeze compared revisions.
`SHA256SUMS.json` inventories the 22 original payload files, preserved locally at
`/Users/tjlzj/Projects/Dynamic/evidence/sweep-native-readonly-20261208/` (plus the
SHA index itself). Those originals include `READONLY_FINDINGS.md`, error excerpts,
and third-party source copies; large/raw duplicates are not included here.
