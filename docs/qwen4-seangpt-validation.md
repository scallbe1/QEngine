# SeanGPT: native Qwen4 GGUF bring-up and parity validation

This is experimental single-token trunk inference, not a production service.
All source weight bytes are BF16/F32. The main three shards contain the
embedded MTP block, which is not executed yet. Do not point this engine
at the parent containing separate vision/MTP files. CPU regressions do not
validate CUDA kernels or the real model.

## Build and inspect

On SeanGPT, with CUDA 13.x and the local repository:

```bash
cd ~/engines/QEngine
git pull --ff-only
MODEL="$HOME/models/Qwen4-35B-A3B-BF16/BF16"
cmake -S . -B build-qwen4 -G Ninja \
  -DQE_BUILD_QWEN4_DEV=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-qwen4 --target qwen4_gguf_inspect qwen4_gguf_decode -j 8
./build-qwen4/qwen4_gguf_inspect "$MODEL"
nvidia-smi
```

The inspect command verifies all 912 headers and estimates four-card
placement; it does not allocate the whole model. The decode command
queries actual free GPU memory and fails if the requested context and
reserve do not fit. Run it only when enough VRAM is available. No command
here stops another inference server or changes its service configuration.

## Capture native logits

Start with 4096 context, not the 1M allocation, and a deterministic
sequence of valid token IDs. Both engines must consume precisely the
same tokens. Use unique output filenames for each experiment.

```bash
TOKENS=248044,1,2,3,4,5,6,7
./build-qwen4/qwen4_gguf_decode "$MODEL" \
  --devices 0,1,2,3 --context 4096 --tokens "$TOKENS" \
  --logits-out /tmp/qwen4-qengine.bin
```

The CLI writes one complete FP32 vocabulary row per input token. It
can also emit greedy generated token IDs with `--generate N` after
parity testing. Generation speed here is not a production benchmark.

## Capture independent llama.cpp logits

Compile the supplied small reference program against the existing
llama.cpp checkout and shared library. Locate the exact build library
directory on your machine:

```bash
LLAMA="$HOME/engines/llama-qwen4"
find "$LLAMA" -name libllama.so -print
```

Set `LIBDIR` to the directory printed by that command, for example
`$LLAMA/build/bin`. If your build uses a different library layout,
adapt the include/link paths; the program has not been compiled against
your installed llama.cpp revision in CI.

```bash
LIBDIR="$LLAMA/build/bin"
g++ -std=c++17 -O2 -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  tools/qwen4_llama_reference.cpp -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" \
  -lllama -o /tmp/qwen4_llama_reference

LD_LIBRARY_PATH="$LIBDIR:${LD_LIBRARY_PATH:-}" /tmp/qwen4_llama_reference \
  "$MODEL/Qwen4-35B-A3B-BF16-00001-of-00003.gguf" \
  "$TOKENS" /tmp/qwen4-llama.bin 4096 24 0
```

The last argument is GPU layers (0 is CPU-only). CPU inference may be
slow but avoids GPU memory conflicts. Run the two programs sequentially
to limit concurrent memory pressure. Both use FP16 K/V and batch one;
the experimental QEngine index cache uses BF16 and can differ.

## Compare

```bash
python3 tools/compare_qwen4_logits.py \
  /tmp/qwen4-llama.bin /tmp/qwen4-qengine.bin \
  --output /tmp/qwen4-parity.json
```

Inspect full-vocabulary top-1 agreement, top-10 overlap, centered cosine,
RMSE and directional KL. A successful comparison script does not itself
prove parity; select explicit acceptance thresholds after reviewing
multiple sequences. First resolve any CUDA build or numerical errors at
short context, then test increasing context and sparse-index selection.
MTP, batched prefill, tokenizer/API integration, long-context execution
and performance tuning are separate remaining work.

## First-token activation parity diagnostics

If vocabulary logits differ substantially, compare intermediate activations
before changing arithmetic. Set QWEN4_TRACE_DIR to a new existing directory
for each run. Trace mode writes only one selected token's F32 tensors (position 0 by default), with no
overwrites. Set QWEN4_TRACE_POSITION to a zero-based prompt position in both engines. It synchronizes device buffers, so do not benchmark in trace
mode. The llama.cpp evaluation callback records named contiguous F32 graph
nodes; graph fusion may hide some nodes. Use one input token (248044) and
identical context/cache settings. Compile the reference runner with the same
include paths as above plus `-lggml-base` (and set the library directory to
the installed llama.cpp build). The exact callback ABI must be confirmed on
the installed revision; CI does not compile against the external llama.cpp.
Compare with `python3 tools/compare_qwen4_activations.py REF_DIR QE_DIR`.
The first relative L2 error above 1% is a diagnostic, not a parity gate.

The reference callback accepts exact original graph labels only. Scheduler-decorated aliases (e.g. `hc_mixed-0 (view)`) are skipped rather than written under misleading duplicate names. If a trace run aborts, use a new output directory and filename; existing files are never overwritten.

For the eight-token BF16 parity case, use `QWEN4_TRACE_POSITION=2` with tokens `248044,1,2` and distinct fresh trace directories. Both engines must process the entire prefix; the callback requests the same graph labels on every step but writes only the selected position, preserving graph reuse. Compare Engram embedding and gated value when those labels are available. Do not interpret a top-1 match alone as full probability parity.

## Offline MoE parity probe

Position 2 first diverges at layer 3 FFN (relative L2 0.2349053), while preceding HC input is 0.00276285 and Engram embedding is exact. Compile `qwen4_moe_probe` and run `qwen4_moe_probe GGUF-DIR REF-TRACE QE-TRACE 3` using the existing position-2 traces. It reconstructs top-eight expert IDs, eighth-to-ninth margins, shared gate and selected expert outputs on CPU using original GGUF weights. It compares full-FP32 activation arithmetic with round-to-nearest-even BF16 inputs to BF16 dot products; this is a diagnostic alternative, not a change to inference. The reconstructed routing is independent, not the actual llama.cpp callback router IDs. A close reconstruction and changed route would support a near-tie sensitivity diagnosis. No additional full-model inference is needed.
