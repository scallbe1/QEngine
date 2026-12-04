# Native Qwen4 development roadmap

## Goal and current status

Support [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on four 24 GiB RTX 3090 GPUs (SM86), EPYC 7443, 256 GB host RAM, Linux. Preserve the original checkpoint weight values, including the n-gram table and MTP head; no automatic conversion to INT4/INT8. KV precision is a separate explicit option. Text inference first; vision is a later milestone, not silently advertised as supported.

Status: foundation only; no Qwen4 inference yet. The upstream backend is not shape-compatible. Do not point the original checkpoint at the existing Flash-Next converter.

## Architecture audit (2026-12-04)

Source: official model card above and upstream `src/flash/flash.h`, `flash.cu`, `tools/convert_flash_next.py`, `server/model_profile.py` at commit 380e3c7afd2daf1f64b29f6cb60c46be6d7af55b. Confirm exact tensor layouts, dtypes, RoPE parameters, and special tokens against the actual downloaded checkpoint and reference code before implementing them.

| Dimension | Upstream Flash-Next | Qwen4-35B-A3B |
|---|---:|---:|
| Hidden | 2560 | 2048 |
| Layers | 48 | 40 |
| Routed experts | 512 | 256 |
| Routed top-k | 10 | 8 |
| Expert intermediate | 640 | 512 |
| DeltaNet QK / V heads | 16 / 48 | 16 / 32 |
| Sparse attention Q / KV heads | 24 / 2 | 16 / 2 |
| Residual branches | 4 | 4 |
| Residual bottleneck | 320 | 256 |
| Native context | 262144 | 1048576 |

Existing dispatch recognizes experimental qwen4_exp (the upstream Flash-Next model); the released qwen4_moe family is different and must not fall through to the default 27B backend. Existing expert layout and splits assume 512 experts and groups of 128 intermediate rows. Existing loader and converter use packed expert weights and quantize some BF16 dense matrices at load. Existing native context gate enables YaRN beyond 262144 and requires RAM KV. These assumptions need explicit architecture-specific implementations. Qwen4's reference tokenizer distinguishes control tokens from ordinary tokens at ID level; use reference token sequences, not merely matching rendered text.

## Work sequence

- P0: fail-closed dispatch and CPU regression tests; inspect pinned original checkpoint config, tensor headers, tokenizer and reference implementation.
- P1: architecture-specific traits and shape checks; parameterize or specialize kernels without regressing Flash-Next. Inventory all hardcoded shapes and layer schedules, including MTP.
- P2: original Safetensors loader, dtype and shape assertions, byte-preserving layouts, BF16 MoE and dense prefill/decode paths. Verify no implicit weight quantization.
- P3: reference tokenizer and chat protocol parity, special tokens, tool calls, reasoning levels; defer unsupported API modes explicitly.
- P4: original n-gram table in host RAM; verify hashes and lookup correctness, investigate page/pinned storage.
- P5: single-stream four-GPU pipeline with per-device memory budgets, BF16 logits/activation comparisons at short contexts. Start with MTP disabled.
- P6: native 1,048,576 context (no YaRN unless official config requires it); configurable KV formats, separate indexer and recurrent state accounting, prompt + output capacity checks. Validate long-context quality and memory.
- P7: native MTP with exact target verification; validate speculative and non-speculative token parity.
- P8: benchmark and optimize on Ampere, document measured throughput, memory and quality; add optional vision after text acceptance.

## Acceptance gates

1. Pin checkpoint revision; record tensor dtypes/shapes and bytes by component. Weight representations must preserve source values. BF16 accumulation policy documented; numerical tolerance defined separately from storage precision.
2. CPU tests cover profile, shapes, header checks, memory planner and tokenizer. CUDA tests compare layer outputs and logits against a reference implementation with fixed inputs; record error statistics and greedy agreement, not an assumed bitwise match.
3. GPU tests progress through 4K, 32K, 128K, 262K, 524K, then 1048576 total prompt plus generated tokens. Include long-distance retrieval, chunking, non-finite checks, cache reuse, generation near the limit, and explicit over-limit rejection. Do not advertise 1M until it passes on the target hardware.
4. Report per-GPU peak allocation, host RSS/pinned memory, prefill and decode rates, precision options and reference quality. GPU fit is not guaranteed until measured. Full BF16 KV and FP8 KV must be reported separately.
5. Preserve upstream model behavior and attribution; maintain README and test commands. Keep changes in focused PRs. Do not merge untested CUDA execution changes.

## Memory planning

The model card lists approximately 35B base + 20B n-gram + 2B MTP parameters, or approximately 114 GB decimal at two bytes per parameter before accounting for vision, exact tensor counts, padding and runtime overhead. Roughly 74 GB decimal of non-ngram language and MTP weights and 40 GB of n-gram weights. Actual tensor inventory determines the budget. Ten sparse-attention layers with two KV heads and head width 256 imply 20 GiB raw BF16 K/V at 1048576 tokens (10 GiB with one byte per element), excluding indexer, scales, MTP, state and buffers. Aggregate VRAM alone does not establish fit: each GPU must meet its own budget. Prefer an explicit one-sequence memory plan, benchmark host KV if needed, and never silently quantize weights or truncate context.

## CPU regression command

`python tests/test_qwen4_profile.py`

This test does not demonstrate working Qwen4 inference.

## Checkpoint inventory (P0/P1)

Run the read-only inspector against the original local checkpoint, not a converted model:

```bash
python tools/inspect_qwen4_checkpoint.py /path/to/Qwen4-35B-A3B --output qwen4-inventory.json
```

No CUDA, torch, or model loading required. It reads config and Safetensors headers, verifies shard membership and tensor byte ranges, and writes tensor names, shapes, dtypes, and byte totals. The architecture checks use model-card values; missing config keys and provisional name-based component categories require review. It does not verify tensor payload hashes or prove weight fidelity. A nonzero result indicates an architecture mismatch, quantization metadata, or invalid input. The report must be reviewed before finalizing the native architecture traits and per-card allocation.

## Architecture specialization (first C++ step)

`src/flash/architecture_traits.h` defines compile-time text architecture dimensions for Flash-Next and Qwen4, derived from the official model card and upstream constants. The current Flash-Next backend aliases only its original traits, preserving all previous values. Qwen4 traits are not connected to execution. The remaining shape-dependent CUDA kernels, tensor layouts, tokenizer, n-gram hashing/shards, MTP layout, residual padding, and RoPE configuration must be implemented and validated separately. No speculative n-gram shard dimensions or token IDs are assumed.

CPU C++ test:
```bash
g++ -std=c++17 -Wall -Wextra -Werror tests/qwen4_architecture_unit.cpp -o /tmp/qwen4_architecture_unit
/tmp/qwen4_architecture_unit
```

## SeanGPT baseline (operator report, 2026-12-04)

llama.cpp Qwen4-35B-A3B, UD-Q8_K_XL transformer weights, BF16 configured Engram embeddings, FP16 KV/MTP cache, native context configured 1048576, xhigh reasoning, batch 6144, microbatch 768, MTP microbatch 512, one draft token, no CPU expert offload configured. Peak decode 115.99 tokens/s and prefill 3588 tokens/s. These are initial peaks, not verified full-depth 1M throughput. Keep original BF16 weights as the primary target and compare controlled workloads with recorded memory use, context depth and build revisions.

## Native checkpoint mapping (P2, host-side)

`src/qwen4/native_weights.{h,cpp}` exposes original tensor bytes through read-only Safetensors mappings and indexed shard lookup. Its typed accessors check requested dtype, shape, and byte count; range copies preserve BF16 bit patterns. Explicit quantization metadata is rejected. F32 and other supported source dtypes can be requested without conversion. Unrelated files are not scanned in indexed checkpoints. The existing upstream header parser is reused, and the P1 audit remains necessary for full structural inventory. This is not a model-specific complete tensor binding, pinned memory manager, CUDA upload path, or executable model yet. Those follow after inspecting the real checkpoint.

CPU regression:
```bash
g++ -std=c++17 -Wall -Wextra -Werror -pthread tests/qwen4_native_weights_unit.cpp src/qwen4/native_weights.cpp src/safetensors.cpp -o /tmp/qwen4_native_weights_unit
/tmp/qwen4_native_weights_unit
```

## GPU weight staging (P2)

The experimental `DeviceWeights` arena validates native BF16 source slices and enforces an explicit per-device weight budget before allocating. Each arena owns its allocations; failed transfers roll back and destruction frees them. The CUDA backend uses synchronous byte copies and restores the caller's device selection. No dtype conversion is performed. This budget accounts for requested weight payload bytes only, not CUDA allocator overhead, KV, indexer, recurrence, or scratch; callers must reserve those separately. No actual model layer placement or inference is wired up.

CPU CI exercises multiple simulated devices, byte fidelity, range checks, budget limits and allocation/copy failure recovery. Optional real-device smoke test (no checkpoint needed):

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_transfer_smoke
./build-qwen4/qwen4_cuda_transfer_smoke
```

The GPU test copies eight bytes to and from each visible GPU and checks exact equality. It is not a throughput benchmark, and neither it nor the library loads the full model yet.

## Four-GPU placement planning (P2/P5)

`tools/plan_qwen4_pipeline.py` consumes the checkpoint inspection JSON and
enumerates contiguous partitions of all 40 trunk layers across one to four
devices. It minimizes the maximum fraction of each GPU budget used, including
fixed tensors, raw trunk KV payload and caller-defined runtime reserves. It
accounts for every tensor exactly once and refuses missing layers, ambiguous
rules or unassigned names. No actual GPU allocations are made.

Create a placement rules JSON using **actual checkpoint names**. Example
schema only (these are illustrative prefixes, not confirmed Qwen4 names):

```json
{
  "layer_prefix": "model.layers.",
  "rules": [
    {"prefix": "model.embed.", "target": "first"},
    {"prefix": "model.head.", "target": "last"},
    {"prefix": "model.engram.", "target": "host"},
    {"prefix": "visual.", "target": "deferred"}
  ]
}
```

Allowed targets: `first`, `last`, `gpu:N` (zero-based device position),
`host`, `deferred`. A rule may override the layer prefix for an explicitly
identified Engram table. Rules must not overlap and must match at least one
tensor. Unknown names, including MTP tensors, must be assigned deliberately.
Deferral is explicit and reported; it is not a working full model.

```bash
python tools/plan_qwen4_pipeline.py qwen4-inventory.json \
  --rules qwen4-placement-rules.json --output qwen4-placement.json \
  --gpu-gib 24,24,24,24 --reserve-gib 2,2,2,2 \
  --host-weight-gib 200 --context 1048576 --kv-bytes 2
```

Use a second output path with `--kv-bytes 1` to compare raw one-byte KV.
This is not an implemented KV format or a complete memory budget: scales,
indexer, recurrent state, MTP KV, scratch and allocation overhead need measured
reserves. The default 2 GiB reserve per card is illustrative only. Host budget
covers assigned tensor payloads, not the OS or runtime. GPU position is not
a CUDA ordinal mapping. No automatic expert offload, no quantization, no
context truncation. Real checkpoint inventory and explicit name mapping are
still required before binding the plan to native GPU arenas.

## Native BF16 expert computation (P2)

The independent experimental CUDA expert primitive reads original BF16
gate, up, and down weights directly and computes
`down(SiLU(gate(x)) * up(x))` with FP32 input, intermediate, and accumulation.
It uses a correctness-first parallel row reduction, not a tuned Tensor Core
kernel. The caller supplies device buffers and a CUDA stream. No weight
quantization, allocations or hidden synchronization occur in the primitive.

The CPU oracle and optional CUDA smoke compare single-token expert output
for odd dimensions and the published Qwen4 2048/512 dimensions on each visible
GPU. This is not a routed MoE layer: checkpoint tensor order, shared expert,
router semantics, batched prefill, residual connections and model-specific
activation rounding are still unverified. The actual reference implementation
must establish numerical tolerances before full inference.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_expert_smoke
./build-qwen4/qwen4_cuda_expert_smoke
```

CPU CI tests only the host oracle. CUDA compilation and execution need
separate validation on the target GPU.

## BF16 expert routing and aggregation (P2)

The CPU routing reference computes BF16 router dot products with FP32
accumulation, deterministic top-k, and an explicit choice of normalized
selected probabilities or full softmax probabilities. A separate sigmoid
helper supports a shared-expert gate. These are candidate primitives;
confirm router score function, normalization, scaling, shared-expert shape,
bias and activation rounding against the pinned official Qwen4 implementation.

The CUDA selected-expert primitive reuses the single-expert kernel and
accumulates weighted outputs on one device in stream order. All selected
expert weights and scratch buffers must already reside on that device.
It accepts explicit host-selected coefficients; it does not run the router
on the GPU, perform multi-GPU expert parallelism, or bind actual checkpoint
tensors. Sequential execution is intentionally correctness-first.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_moe_smoke
./build-qwen4/qwen4_cuda_moe_smoke
```

CPU CI tests routing stability, ties, 256-expert top-8 selection, BF16
dot products, shared gating and invalid logits. The optional CUDA test
compares two routed experts plus a shared expert with a CPU reference on
each visible GPU. Neither test certifies a full Qwen4 layer.

## Full-precision host Engram table (P4)

`EngramTable` is a read-only row-gather interface over the original BF16
Safetensors mappings. It supports explicitly ordered, uneven two-dimensional
shards and checks their dtype, shape and byte count through NativeWeights.
Gather preserves every 16-bit value exactly, including signed zero, subnormal
and NaN bit patterns. Requests are validated before any output is changed.
No full table duplication, implicit quantization or GPU allocation is needed.
The owning NativeWeights object must remain alive.

This is a memory-mapped host lookup, not a guarantee of pinned or resident
RAM; Linux can fault pages back from storage. Actual Qwen4 tensor names,
physical table order, row width, hashing/token history, projection/gating,
and transfer overlap must be verified against the pinned original checkpoint
and reference implementation. No unverified hash is used. CPU regression
covers shard boundaries, nonuniform lengths, duplicate indices, order,
bit patterns, and invalid requests. No model forward pass is wired up.

```bash
g++ -std=c++17 -Wall -Wextra -Werror -pthread tests/qwen4_engram_table_unit.cpp src/qwen4/engram_table.cpp src/qwen4/native_weights.cpp src/safetensors.cpp -o /tmp/qwen4_engram_table_unit
/tmp/qwen4_engram_table_unit
```

## Gated DeltaNet recurrence (P2/P5)

The independent single-token FP32 recurrence follows the upstream
Flash-Next delta-rule ordering: decay state, predict with normalized K,
apply beta-weighted error outer product, then read with normalized/scaled Q.
The primitive supports grouped value heads and explicit per-head decay/beta.
It does not allocate, convert weights, or synchronize the stream. Its state
is committed immediately; speculative verification must use a separate
rollback or deferred-commit design.

Qwen4's exact Q/K normalization, gate/decay parameterization, head ordering,
causal convolution, BF16 projections, output gating/norm and reference
activation rounding must be verified and implemented before a complete
layer is possible. The CPU oracle covers analytic state updates and edge
gates. The optional GPU test compares output and state over eight successive
tokens at odd dimensions and candidate Qwen4 16/32 heads, 128/128 widths.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_delta_smoke
./build-qwen4/qwen4_cuda_delta_smoke
```

This is a correctness-first recurrent kernel, not a chunked prefill or
performance implementation. CPU CI cannot certify CUDA compilation or
device execution. Existing Flash-Next execution remains unchanged.

## DeltaNet input components (P2/P5)

Correctness-first CUDA primitives add native BF16 row-major projection,
four-tap causal convolution with committed FP32 history, Q/K L2 normalization
with explicit epsilon and Q scaling, and stable decay/beta transforms.
The latter accepts a pretransformed nonpositive A coefficient, not A_log.
These follow the upstream Flash-Next conventions; exact Qwen4 layouts,
biases, normalization and rounding still require official reference parity.
No implicit weight quantization, allocator or synchronization is introduced.

CPU analytic tests and optional per-GPU smoke compare projection, three
successive convolution history updates, normalization and gate values.
The 8192x2048 projection test uses candidate combined Q/K/V dimensions.
A full layer still needs verified tensor bindings, output gated RMS
normalization/projection, integration with recurrence, chunked prefill
and speculative state management.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_delta_components_smoke
./build-qwen4/qwen4_cuda_delta_components_smoke
```

CPU CI does not compile CUDA or execute GPU tests.

## Integrated DeltaNet single-token mixer (P2/P5)

The experimental forward wrapper connects BF16 QKV/a/b/z projections,
causal convolution, Q/K normalization, decay and beta, recurrent state,
gated RMS normalization and BF16 output projection. Caller-owned device
buffers and a stream are required. State and convolution history are
committed immediately. The CPU composition and analytical scalar regression
provide a reference, with optional multi-token GPU comparison at candidate
Qwen4 dimensions. No implicit quantization or internal allocations.

This is a candidate mixer, not a complete transformer block or verified
Qwen4 inference. It assumes contiguous Q/K/V ordering, separate a/b/z
matrices, shared per-head RMS weights and sigmoid gate; FP32 normalized
activations intentionally differ from upstream BF16 rounding. Confirm
these choices against the pinned checkpoint/reference before binding.
Input normalization, hyper-connections, MoE integration, chunked prefill
and speculative rollback are not included.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_delta_forward_smoke
./build-qwen4/qwen4_cuda_delta_forward_smoke
```
CPU CI cannot certify CUDA compilation or execution.

## Selected-token attention (P2/P5/P6)

The experimental single-token attention primitive implements grouped-query
attention over explicit, sorted, unique causal row IDs per query head.
It reads contiguous FP16 or BF16 K/V payloads without additional cache
quantization, computes FP32 dot products, stable softmax and weighted
value reduction. The CPU oracle uses double accumulation independently.
Invalid device row IDs or nonfinite scores yield NaN output for that head
without invalid cache reads; callers must check before committing a token.
The position field accepts up to 1048575; scratch scales with the selected
rows, not context capacity. No allocation, synchronization or KV writes.

This is only the selected-row attention math, not the Qwen4 indexer,
block expansion/tail policy, RoPE, projection, cache management or full
layer. FP8 KV, paging and distributed attention remain future work.
The CPU test validates causal rejection, grouped heads, extreme logits,
16-bit formats and the 1M dimension limit. The optional CUDA smoke uses
candidate 16/2 heads, width 256 and 2048 selected rows over 4096 allocated
rows plus an odd-size FP16 case. It does not allocate a million-token cache.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_attention_smoke
./build-qwen4/qwen4_cuda_attention_smoke
```

CPU CI does not certify CUDA compilation or execution. Correctness-first
serial softmax and per-head value loops are not performance targets.

## Sparse block index scoring and causal selection (P2/P6)

The candidate indexer scores completed blocks using the upstream Flash-Next
sum of rectified query-head dot products scaled by inverse square root of
head width. CUDA reads original BF16 pooled key payloads and FP32 queries;
CPU reference uses double accumulation. Host selection expands top-ranked
completed blocks into sorted unique token IDs and always includes the
incomplete causal tail. Exact-budget mode uses earlier block IDs to break
ties; threshold-tie mode matches upstream threshold compaction but may
exceed the nominal budget (even the selected-attention primitive's current
65536 row limit). Callers must check capacity, never truncate implicitly.

CPU tests include 1M logical positions, short-context bypass behavior,
ties, nonfinite scores and causal boundaries. GPU smoke compares score
arrays at candidate 4x128 index dimensions and rejects nonfinite scores.
GPU-native top-k, pooled-key preparation (normalization, RoPE, BF16
rounding), token-to-query-head list replication, and cache updates are
not implemented here. Actual Qwen4 index policy must be verified against
the pinned reference; this is not a complete indexer or 1M inference.
The CUDA score kernel is correctness-first, and host selection incurs a
transfer; it is not the eventual optimized decode path.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_index_smoke
./build-qwen4/qwen4_cuda_index_smoke
```
CPU CI does not certify CUDA compilation or execution.

## Native RoPE and index preparation (P6)

Adds partial half-split rotary embedding at explicit native positions through
1048575, with caller-supplied theta and double precision phase calculation.
No automatic YaRN or context scaling. Candidate upstream index preparation
uses RMS normalization with configurable weight offset, completed-block mean
pooling of BF16 raw keys, BF16 round-to-nearest-even at the pooled mean and
final key, and RoPE at the block start. Query preparation takes one head at
a time. Raw-key history and completed-block commit remain caller-managed.

CPU analytic tests cover position zero and maximum position, BF16 tie rounding,
pooling, normalization and invalid block alignment. Optional GPU smoke covers
128/256-wide buffers with 64 rotary dimensions at endpoint positions.
These are candidate conventions, not verified Qwen4 tensor layouts or native
frequency configuration. Theta 1e7 is a test parameter, not an asserted
checkpoint value. Actual checkpoint parity, cache writes, sequence history,
projection integration, CUDA validation and optimized prefill remain open.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_rope_smoke
./build-qwen4/qwen4_cuda_rope_smoke
```
CPU CI does not certify CUDA execution.

## Explicit native 16-bit KV cache (P6)

The experimental cache owns contiguous per-layer K and V arrays on a
specified GPU, with exact raw-byte accounting and explicit FP16/BF16 format.
All allocations are checked against a caller-provided budget before
allocation; partial allocation failures release prior allocations. Host
or same-device append preserves supplied 16-bit values, requires the exact
next position and format, and exposes a row only after both copies succeed.
A failed append may leave inaccessible bytes in the next row. Logical
truncate validates every layer first and does not restore other recurrent
or index state. Caller synchronizes preceding asynchronous work.

The optional CUDA smoke exercises both formats, host/device append,
attention over committed rows, and rollback/reappend. CPU mock tests check
budgeting, rollback, failure injection and 20 GiB raw payload for ten
candidate sparse layers at 1M capacity. No million-token GPU allocation
is tested. This cache is contiguous and synchronous, not paged or tuned;
no FP8, automatic format conversion, MTP state rollback, pooled index
cache or multi-device coordination is implemented. Runtime memory reserves
remain separate. No implicit context truncation or weight quantization.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_kv_smoke
./build-qwen4/qwen4_cuda_kv_smoke
```
CPU CI does not certify CUDA compilation or execution.

## Integrated sparse mixer (P2/P6)

Candidate single-token CUDA wrapper connects separate BF16 Q/K/V/gate and
index projections, RMS/partial RoPE, explicit 16-bit KV conversion, index
raw-key ring and pooled keys, host block selection, selected attention,
sigmoid output gating and BF16 output projection. Uses caller-owned buffers.
The cache position drives append/retry. Output readback checks finiteness
and restores this layer's logical KV length on post-append failure. Index
state is not a general rollback mechanism; truncating into older blocks
requires restoring the raw-key ring. All operations are correctness-first
and synchronous; host score selection and validation are not a throughput
implementation. Candidate tensor layout, normalization and gate semantics
remain unverified against the official model. No full transformer block,
GPU-native selection, FP8 cache or million-token allocation is demonstrated.

CPU tests validate shape, selection capacity and per-layer rollback.
Optional six-token GPU smoke checks FP16 and BF16 on each visible device
with synthetic constant weights through completed block and tail boundaries.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_sparse_forward_smoke
./build-qwen4/qwen4_cuda_sparse_forward_smoke
```

## Hyper-connection read and write (P2/P5)

Experimental single-token primitives implement candidate upstream
Flash-Next hyper-connections: independent branch RMS normalization,
native BF16 low-rank down/up projections, SiLU bottleneck, sigmoid read
gates and mean branch mixing, and residual injection via twice-sigmoid
branch coefficients. FP32 residual state; explicit BF16 activation rounding
at normalized, latent and mixed boundaries. The logical matrices omit
upstream kernel padding and quantization. No allocation or synchronization.

CPU analytic regression and optional CUDA smoke compare read/write over
three successive updates, including candidate 4 branches, hidden 2048,
rank 256. Actual checkpoint layout, norm offsets, rounding and final
residual reduction must be confirmed against official reference. No
complete transformer block, model binding or CUDA validation yet.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_hc_smoke
./build-qwen4/qwen4_cuda_hc_smoke
```

## Candidate transformer block composition (P2/P5)

A single-token block now composes two independent hyper-connection reads
and residual writes, either DeltaNet or sparse attention, and BF16 expert
execution. Router logits are projected on the GPU and read back for host
top-k and optional shared gating. The shared expert currently requires
the same intermediate width as routed experts. This is not an assertion
of official checkpoint layout or router semantics. All device buffers
and weight bindings remain caller-owned; no implicit weight quantization.

The block progress record enforces sequential positions and becomes
poisoned before the first update, clearing only after a successful
synchronized finite residual check. Any execution failure requires
restoring ALL affected state or restarting the sequence. No transactional
rollback or MTP integration is claimed. CPU tests cover exact phase ordering,
position limits and injected failure. Optional GPU smoke runs a synthetic
DeltaNet block with zero mixer and expert output; sparse wrapper and
nontrivial official-reference full-block parity remain untested.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_block_smoke
./build-qwen4/qwen4_cuda_block_smoke
```
Engram computational integration, actual checkpoint tensor bindings,
embedding/head, cross-device orchestration and CUDA validation remain open.

## Engram computation and optional block injection (P4)

Candidate upstream n-gram hash uses explicit per-head ranges, wraparound
64-bit multiplication, signed modulo and EOS boundary handling. Exact
released-model hash constants, table shard ordering, token history and
layer placement must be supplied and verified; no defaults asserted.
Host gather preserves original BF16 row bits. CUDA widens embeddings for
BF16 key/value projections, per-branch RMS-normalized signed-square-root
similarity gating, dilated causal convolution and residual injection.
Caller-owned FP32 history is committed immediately. Optional block hook
runs before the first hyper-connection read under the poisoned-state guard.
Caller supplies row IDs and the specific layer; no automatic placement.

CPU analytic tests cover hash overflow/EOS/ranges and dilated history.
Optional CUDA smoke compares residual/history across a synthetic sequence.
The host gather/block hook is not independently exercised by CUDA smoke;
actual checkpoint, model parity, CUDA build and GPU execution remain open.
Synchronous staging is correctness-first; pinned double-buffered gathering
and speculative history restoration remain future work.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_engram_smoke
./build-qwen4/qwen4_cuda_engram_smoke
```

## Native token embeddings and output head (P2/P5)

Token lookup widens the selected original BF16 embedding row and replicates
it into every residual branch, matching the upstream candidate convention.
The final learned HC mixer uses only rank down-projection rows, not an
injection matrix; its existing per-branch RMS normalization supplies the
head input normalization. No extra unverified final norm is added. A
separate original BF16 vocabulary projection emits FP32 logits in token-ID
order, either for the full table or an explicit contiguous slice. Embedding
and head tying is an explicit caller decision, not inferred. CPU greedy
selection validates finite logits and breaks ties by lower token ID.

CPU analytic tests cover lookup, final read without injection weights,
vocabulary slices and greedy selection. Optional CUDA smoke compares
synthetic token IO and final mixer at small vocabulary sizes, including
candidate hidden 2048, rank 256, four branches. No full checkpoint logits
or CUDA execution have been validated. Production full-vocabulary
throughput, tokenizer, sampling, checkpoint bindings and multi-GPU
orchestration remain outstanding.

```bash
cmake -B build-qwen4 -G Ninja -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_cuda_token_io_smoke
./build-qwen4/qwen4_cuda_token_io_smoke
```

## Candidate checkpoint binding manifest (P2/P3)

The header-only binder consumes the existing audit JSON and enumerates
required trunk tensor roles, validating exact names, BF16 dtype, logical
shapes and byte counts. It records fused expert layout, interleaved Q/gate,
index projection splits, HC injection concatenation and derived FP32
DeltaNet parameter transforms. Tied embeddings require an explicit flag.
The candidate layout is derived from upstream Flash-Next naming; it has
NOT been verified against the released Qwen4 checkpoint. In particular,
norm/conv shapes, BF16 A_log/dt_bias, shared-expert width and Engram placement
may differ. Reject rather than reshape, alias or coerce a mismatch.
Unclassified tensors fail unless explicitly deferred with nonoverlapping
prefixes. Deferred tensors are retained in the manifest, not discarded.
MTP, vision and Engram table shard mapping are not validated by this
trunk binder; no runtime GPU binding or tensor staging is performed.

Run against an original (not GGUF or quantized) safetensors directory:

```bash
python3 tools/inspect_qwen4_checkpoint.py /path/to/Qwen4-35B-A3B --output qwen4-inventory.json
python3 tools/bind_qwen4_checkpoint.py qwen4-inventory.json --output qwen4-bindings.json \
  --expert-layout fused --engram-layer 1 --engram-width 2048
```

The flags above are candidate settings, not verified model properties.
Inspect the actual inventory and add exact deferred prefixes as appropriate.
The binder emits mismatch diagnostics even when candidate validation fails.
A successful header report is not inference verification. Synthetic CPU
tests exercise complete candidate role coverage, both expert layouts,
ties, rejection and accounting; no payload is loaded. The next binding
step must construct runtime descriptors from verified tensor spans and
stage them without changing original weight bytes.

## Runtime staging from candidate binding manifest (P3)

RuntimeBindings checks successful PR22 manifest headers against the actual
mapped native checkpoint before allocation. Stage requests split interleaved
Q/gate and index Q/K projections and concatenate HC down/injection rows.
Fused expert weights remain contiguous, with original BF16 bytes.
Only derived DeltaNet A=-exp(A_log) and dt_bias are widened to FP32.
StagedBindings validates ranges and exact output budgets before allocation,
copies synchronously and releases all allocations on error. CPU mock tests
exercise Q/gate layout, derived parameter values, budget and copy failures.
Manifest role counts and names are not independent proof of released-model
completeness; actual checkpoint inventory, shape parity, fused expert
pointer descriptors, stage placement, tied-weight deduplication and CUDA
validation are still required. This is not a model executor.

## Native GGUF source (PR24)

Reuse the existing read-only GGUF reader with CPU-only type helpers. The Qwen4 wrapper requires a complete split set, qwen4exp architecture, nonoverlapping bounded tensor ranges and exclusively BF16/F32 payloads. Logical shapes reverse GGML dimensions; original bytes are never converted. Pass the BF16 subdirectory, not the parent containing separate MTP and vision files. The uploaded inventory shows 40 trunk layers and embedded block 40 (MTP); avoid loading duplicate separate MTP weights. Actual model load and numerical execution still need validation.

## Exact GGUF header schema and placement (PR25)

The supplied model inventory establishes 912 tensors across three main shards: 40 trunk layers, one embedded MTP layer, independent token embeddings and output head, and a single BF16 Engram table (160003584 x 128). FP32 norm/router/conv/decay tensors remain FP32. No separate MTP weights are required. Strict metadata, tensor name, logical shape and dtype validation is available via `qwen4_gguf_inspect`. The contiguous planner estimates FP16 KV, pooled BF16 index, recurrent and Engram state plus configurable reserve. It does not measure live CUDA free memory, allocate caches, or establish numerical inference parity. Example CPU-only inspect build: `g++ -std=c++17 -O2 tools/qwen4_gguf_inspect.cpp src/qwen4/gguf_weights.cpp src/qwen4/gguf_schema.cpp src/dsv4/gguf_reader.cpp -o /tmp/qwen4_gguf_inspect` then `/tmp/qwen4_gguf_inspect ~/models/Qwen4-35B-A3B-BF16/BF16`.

## Native FP32 parameter arithmetic (PR26)

GGUF F32 routers, grouped normalization and convolution parameters now remain native via a non-owning BF16/F32 parameter view in CPU and CUDA arithmetic. The GGUF path must select norm_offset=0 for pre-folded gamma and disable explicit HC BF16 activation rounding to match the supplied llama.cpp graph. Engram zero-dot gating can select exact zero sign as in that graph. Original candidate defaults remain available for previous tests. DeltaNet sigmoid gate is confirmed by the supplied llama.cpp implementation; A and dt already stored as FP32 must not be transformed again. Actual CUDA and numerical parity are outstanding; text-only scalar positions use identical axes of IMRoPE, and index cache precision/selection ties still need parity checks.

## GGUF stage weight ownership and typed layer bindings (PR27)

Stage tensor names derive from a contiguous plan. Source headers and aggregate weight budgets are checked before allocation. BF16/F32 bytes remain exact; interleaved Q/gate rows are copied into two contiguous views in one allocation. DeltaNet QKV/Z and beta/alpha split by offset, F32 decay is used as stored, and all 256 experts are typed views into their three original stacked matrices. Engram table can be a non-owning contiguous host mapping. Mock regression checks exact BF16/F32 payloads, budget and rollback. CUDA execution, state allocation, typed descriptor integration and numerical reference parity remain pending.

## Contiguous single-token trunk stage executor (PR28)

Builds typed GGUF layers, per-layer recurrent and FP16 KV/index states, one shared stage scratch allocation set, host Engram gather from the original mapping, and optional final vocabulary logits. State is committed in order, failed stages are poisoned, and actual allocated state/scratch bytes must match the estimate. Supports one text sequence; no MTP execution, batching, rollback or context eviction. Host residual handoff is correctness-first. CPU regression checks memory accounting; CUDA compilation and execution on SeanGPT are still required.

## Multi-GPU trunk model executor and CLI (PR29)

The model validates the native GGUF, queries actual free VRAM on selected devices, plans and allocates contiguous stages, and runs tokens through all 40 trunk layers with host-staged FP32 residual handoffs. Tracks Engram token history across stages and poisons the sequence on any partial failure. `qwen4_gguf_decode` consumes explicit token IDs and can dump full FP32 logits per prompt token for comparison. Greedy generation is experimental. No automatic CPU or quantized fallback, MTP, multimodal inputs, tokenizer integration, batched prefill, API integration, or GPU validation. Start with a small context before 1M.

## Independent numerical parity harness (PR30)

See [SeanGPT bring-up and parity validation](qwen4-seangpt-validation.md). A separate llama.cpp C API reference captures full FP32 logits on identical token IDs; the Python comparator reports directional KL, RMSE, centered cosine and top-k agreement. CPU tests validate metrics and trace rejection. Actual reference C++ compilation, CUDA build, real logits parity and 1M execution remain unverified.

## First-token DeltaNet head-order correction

Real BF16 GGUF activation comparison: embedding exact, initial HC relative L2 0.000439, layer 0 DeltaNet output relative L2 0.799092. The candidate GGUF path now uses cyclic value-to-key head mapping (value head modulo key-head count), rather than original grouped repeat-interleave. Original grouped layout remains available for other callers. Synthetic CPU test distinguishes the two layouts. This is a targeted correction hypothesis for the reordered GGUF format; actual CUDA activation and logits parity must be measured before declaring it correct.

## SeanGPT runtime evidence after PR34

Native CUDA build and 912-tensor BF16 checkpoint load succeeded. Eight-token comparison changed from 0/8 to 8/8 top-1 agreement; mean KL 4.50271 to 0.0415242. Positions 0 and 1 have KL near 1e-5, but position 2 reaches 0.164126. Extend tracing to the selected prompt position and Engram activations; do not assume full probability parity or long-context correctness. MTP remains pending.

## Position-2 MoE parity investigation

Position-2 selected-token tracing verifies exact Engram embedding and close recurrent/sparse operations until layer 3 FFN: HC input relative L2 0.00276285, FFN output 0.2349053. Add offline native-weight router/selected-expert reconstruction to distinguish a top-k boundary change from expert arithmetic. Test BF16 activation-rounding as a diagnostic policy only; preserve production arithmetic until evidence supports a change.
