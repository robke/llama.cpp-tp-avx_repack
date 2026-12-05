# Socket-local Q4_K weight repacking

This in-house branch extends the CPU NUMA tensor-parallel backend from `MonakaResearch/llama.cpp:naman/numa-tp-dev` at commit `0119ceeb8988bfae87a43ea8506cb75f1946d343`. It reuses GGML's CPU_REPACK 8-row Q4_K kernel on weights already partitioned between sockets. Each rank keeps its original NUMA allocation. Loading changes the order of quantized bytes in eligible shards and allocates small buffer descriptors. The GGUF and its tensor types stay in canonical form. [Upstream NUMA PR](https://github.com/ggml-org/llama.cpp/pull/32461)

## Launch Qwen3-235B-A22B on lamas

Run the following as `llama` in a local shell. The three installed GGUF shards belong in the same directory. Pass the first shard to the CLI and it discovers the other two. The model uses both NUMA nodes and previously used about 105 GiB resident for short-context evaluation.

```sh
cd ~/llama.cpp-tp-repack
export GGML_CPU_NUMA_DEVICES=1
export GGML_CPU_NUMA_REPACK=1
MODEL="$HOME/models/Qwen3-235B-A22B-Q3_K_M/Qwen3-235B-A22B-Q3_K_M-00001-of-00003.gguf"

numactl --physcpubind=0-55 ./build/bin/llama-cli \
    -m "$MODEL" -sm tensor -dev NUMA0,NUMA1 --repack \
    -t 56 -tb 28 -c 4096 -np 1 -fa on --fit off --load-mode mmap --offline
```

Enter your prompt when loading finishes. Type `/exit` to quit. This CLI starts its own loopback-only server by default. The two exports are the required environment settings in a fresh shell. The first exposes the CPU NUMA devices and the second enables socket-local Q4_K repacking. `--physcpubind` allows workers on both sockets and leaves per-rank memory placement to the backend. The example uses 56 decode threads, 28 prompt threads, one sequence and a 4,096-token context. To check device discovery before loading any weights, run `./build/bin/llama-cli --list-devices` after the exports. Look for both `NUMA0` and `NUMA1`. The generic CPU-only CLI parser can print a GPU-offload warning for `-sm tensor`. For a placement check, add `-lv 5` and look for the loader selecting both NUMA devices and allocating the model buffer on `Meta()`.

## Build and reproduce the benchmark

The tested configuration is Linux x86-64 on two Xeon Gold 6132 sockets, native AVX2/AVX-512, with GGML CPU repacking and OpenMP enabled. Run these commands from the repository root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DGGML_CPU_REPACK=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build --parallel 28 \
    --target llama-cli llama-bench llama-perplexity test-numa-q4 test-quantize-fns
ctest --test-dir build -R '^test-(numa-q4(-meta)?|quantize-fns)$' --output-on-failure
```

To reproduce the 56-thread 235B throughput measurement, use the same exports and `MODEL` value as above. The benchmark uses explicit transfers and times prefill and decode separately. Chat uses mmap for loading.

```sh
numactl --physcpubind=0-55 ./build/bin/llama-bench -m "$MODEL" \
    --load-mode none -sm tensor -dev NUMA0/NUMA1 -t 56 -p 512 -n 128 -b 512 -ub 512 -r 3
```

For the 28-thread physical-core benchmark on this host, change the mask to `0-27` and the thread count to `-t 28`. Check CPU numbering with `lscpu -e=CPU,CORE,SOCKET,NODE` before using these masks elsewhere. The bench tool uses a slash for simultaneous devices. The CLI and perplexity tool use a comma. To measure plain TP, set `GGML_CPU_NUMA_REPACK=0` and repeat the same command. The repacking feature defaults to off. Disabling extra weight buffers with `llama_model_params.use_extra_bufts = false`, `llama-bench --repack 0` or `llama-cli --no-repack` also disables this path. Ordinary CPU_REPACK has its own existing selection rules.

## Integration and fallback

| Integration point | Responsibility |
|---|---|
| `src/llama-model-loader.cpp`, `src/llama-model.cpp` | Reuse the loader's resolved operation, layer role and extra-buffer policy. Tag regular 2D-matmul candidates in repeating layers assigned to a meta device. Skip duplicated, reshape-permitted and lazy-read tensors. Embedding lookup, expert-indexed multiplication and output heads use their existing paths. |
| `ggml/include/ggml.h`, `ggml/src/ggml-backend-meta.cpp` | The weight flag describes immutable left operands of MUL_MAT. The meta allocator offers a shard to the device only for a simple row or column split. Mirrored, segmented, repeated or statically viewed weights retain their original storage. The meta buffer owns accepted aliases and the backing allocations. Its placeholder address requires the existing staged backend-transfer path for explicit loading. |
| `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-cpu/ggml-cpu.cpp` | An optional registry procedure creates an alias. The Linux CPU provider requires the explicit environment switch and an actual NUMA owner buffer. Other devices can decline. |
| `ggml/src/ggml-cpu/repack.cpp` | Select a nonempty, contiguous 2D Q4_K shard with eight-row alignment, an AVX2-capable CPU and an upstream repack trait. The alias implements canonical full, partial and strided transfers and clear, and uses the existing CPU_REPACK traits for computation. The storage codec interleaves quant nibbles, FP16 deltas and 6-bit scale/min metadata with GGML's `make_block_q4_Kx8`. |

Weights can mix types within a model or layer. Unsupported shards stay canonical and use the original backend. The fast path covers ordinary matmul with FP32 activations. Views or other consumers must not opt a shared weight into the exclusive-matmul contract. Check that contract when extending the loader to a new kind of weight. Dynamic backend builds, other ISAs, training and heterogeneous CPU/accelerator graphs have no validation claim here.

## Arithmetic and regression tests

`test-numa-q4` uses random canonical blocks by default. It checks full-byte readback, equality to ordinary upstream CPU_REPACK storage, cross-tile partial updates, nonzero clear, strided writes and rejected shapes. The arithmetic oracle decodes canonical Q4_K fields directly and accumulates their product with the actual Q8_K codes and scales in FP64. Both the plain GGML matmul graph and the scalar dot use those Q8_K rows directly. The packed GEMM operand interleaves those same rows. This distinguishes multiplication error from separate activation quantizers. Normal GGML graph controls compare the alias to upstream CPU_REPACK for batch sizes 1, 4, 17 and 20, including GEMV tails. The separate meta test exercises allocation, scatter, gather, fallback and clear on two actual NUMA devices and skips when they are unavailable. [Arithmetic and meta-buffer test](../../tests/test-numa-q4.cpp)

For a real matrix, supply the GGUF shard **containing** the named tensor, the tensor name, split axis (0 for input columns or 1 for output rows), and rank (0 or 1). Optionally supply contiguous FP32 activation rows with the local input width. Short fixtures repeat across the batch. The test checks all stored bytes of the slice. The FP64 arithmetic test samples up to 128 evenly spaced output rows per token.

```sh
build/bin/test-numa-q4 "$MODEL" blk.0.ffn_gate.weight 1 0
build/bin/test-numa-q4 "$MODEL" blk.0.attn_q.weight 1 1 "$ACTIVATIONS"
python3 tests/test-numa-q4-model.py "$MODEL" "$CORPUS" results-q4-run1 \
    --bin build/bin --cpus 0-27 --threads 28
```

The optional model runner uses a local corpus of at least 128 tokens. It compares explicit and mmap transfers within each layout using the perplexity tool's encoded score files, then stores raw per-repeat benchmarks and commands in a new directory. Use `--packed-reference` with an approved same-layout score file to catch version regressions. Use `--min-decode-ratio` to enforce a site-calibrated performance floor. The scorer encodes probabilities, so these checks supplement the FP32 graph comparisons. A cross-layout match on top tokens alone cannot validate arithmetic. For release evidence, keep raw teacher-forced logits on identical histories, report KL and its largest outliers, and measure prefill separately from decode. [Model regression runner](../../tests/test-numa-q4-model.py)

## Numerical results on the tested host

A loader audit compared all 768 eligible dense Qwen3-32B shards (15,099,494,400 bytes) and all 372 eligible Qwen3-235B shards (1,882,718,208 bytes) against ordinary CPU_REPACK and against their complete canonical upload. Every byte matched, including scale/min metadata. The 235B shards comprised 188 attention-output and 184 value-projection shards. Running that model with the in-house packer reproduced all 86,147,712 FP32 logits from the independent CPU_REPACK weight upload byte for byte.

For actual layer-zero dense query and gate weights and 235B attention-output weights, both socket ranks passed against the scalar FP64 reference with captured activations. Relative L2 was at most 3.80 × 10⁻⁷ for fixed-operand plain GGML matmul, 1.62 × 10⁻⁷ for packed GEMV, and 2.93 × 10⁻⁷ for packed GEMM. All output elements matched the upstream packed graph bit for bit at batch sizes 1, 4, 17 and 20. The prototype's nonzero buffer clear had corrupted packed scale metadata. The maintained codec passed both a direct clear regression and the parent meta-buffer clear regression.

The dense CPU control, plain TP and packed TP each reproduced its own saved full-vocabulary FP32 logits across 63 positions. Comparing dense plain TP with packed TP on the same histories gave 57/63 identical top tokens and mean KL 0.00846 nats. Ordinary CPU packing itself also changed six top tokens in this control. On 235B, 504 teacher-forced batched positions gave plain/packed perplexity 4.384/4.362, top-token agreement 491/504 and mean KL(plain ‖ packed) 0.00819 nats. At passage 7, position 105, the same top token had probabilities 0.559 and 0.942 (KL 0.622). The 63 sequential prose positions gave 58 matching top tokens and mean KL 0.02092.

In a separate dense eight-token trace, the first attention input was identical. After attention, the FFN input differed by 2.37 × 10⁻⁷ relative L2. At the final normalization, the same Q8_K quantizer gave 1,956 different codes out of 5,120. Propagation through the graph and subsequent activation quantization can amplify small kernel rounding differences.

The largest 235B outlier also has a batch-dependent upstream component. With the same first 106 tokens, batch length and output mask, replacing only the following 21 tokens gave earlier target probabilities of 0.942, 0.594 and 0.694. Selectively disabling GGML’s tiled indexed-expert multiplication gave byte-identical full-vocabulary logits across all three suffixes (probability 0.524). Disabling only regular tiled matmul preserved suffix dependence. The first default result matched the uninstrumented release run exactly. This isolates an existing expert-dispatch effect for this input. The best probability estimate and its prevalence on other inputs remain open. The in-house feature keeps upstream expert dispatch unchanged.

## Validated performance

The table gives mean single-stream tokens/s on the two-socket host above, across three repeats per configuration. Each pair is plain TP → packed TP. Prefill used 512 tokens, batch/microbatch 512. Decode used 96 tokens for dense Qwen3 and 128 for the MoE. Both paths loaded the same GGUF with explicit transfers. The recorded model SHA-256 prefixes are `e41ec56ddd37` for dense Qwen3 and `d24ecda8ba19`, `679727e1c755`, `5c2a0245dae4` for the three MoE GGUF shards in order.

| Model | Threads | Prefill tokens/s | Decode tokens/s | Decode gain |
|---|---:|---:|---:|---:|
| Qwen3-32B Q4_K_M | 28 | 26.73 → 35.73 | 5.19 → 7.43 | +43.2% |
| Qwen3-32B Q4_K_M | 56 | 29.07 → 38.33 | 6.93 → 7.79 | +12.3% |
| Qwen3-235B-A22B Q3_K_M | 28 | 29.76 → 31.00 | 5.63 → 6.72 | +19.3% |
| Qwen3-235B-A22B Q3_K_M | 56 | 23.98 → 24.43 | 7.92 → 8.76 | +10.6% |

The 235B mixed-quant GGUF occupies 104.72 GiB. Only eligible Q4_K weights use this optimization. The dense packed 56-thread decode repeats spanned 7.44–7.96 tokens/s. Measure on the target host before adopting a regression threshold. These runs cover short-context inference.

On the research host, `~/numa-research/q4-validation/validation.md` indexes the model fixtures, raw logits, commands, per-repeat measurements and complete reference comparisons.

## Updating the base

Keep the loader fix, local storage/layout change and tests as separate commits. Record the exact old and new NUMA base SHAs. Create a fresh integration branch from the new base and inspect upstream changes to meta buffer host accessibility, allocation and ownership, split-axis transfers, weight-use classification, and CPU_REPACK type selection. Drop a local change only when the corresponding tests pass with its upstream replacement.

Review `make_block_q4_Kx8`, the Q8_K activation quantizers and upstream CPU trait dispatch on each update. An upstream change in interleave width or eligible CPU layout also requires a change to the inverse codec or a fallback. Build from a fresh directory, run the scalar/graph and two-node tests, then run representative dense and over-one-node MoE models with identical GGUFs, prompts, thread masks, batch sizes and load mode on both revisions. Check plain CPU and plain TP first, compare packed logits and memory placement, then compare repeated prefill/decode measurements. Archive discrepant inputs and the linked binary hashes before changing a tested reference.
