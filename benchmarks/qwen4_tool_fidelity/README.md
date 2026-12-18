# Qwen4 tool argument fidelity

This fork-only probe separates generation errors from tool argument parsing errors.
It accompanies [the investigation](https://github.com/vllm-project/vllm/issues/75108)
and [the parser fix](https://github.com/vllm-project/vllm/pull/74816).

## Run one group

Start a fresh server with Qwen4-35B-A3B-FP8 and the flags below.
Run the client once per server, using a new output file outside the checkout.
No tools are executed. The client saves the raw responses and generated token IDs.

```bash
vllm serve "$MODEL" --served-model-name qwen4-35b-a3b --trust-remote-code \
  --tensor-parallel-size "$TP" --enable-prefix-caching --max-model-len 8192 \
  --max-num-seqs 8 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.91 \
  --disable-flashinfer-autotune --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice \
  --tool-call-parser qwen4 --reasoning-parser qwen4 --enforce-eager

uv run --no-project replay.py "$OUTPUT" --port 8000
```

For the decode graph group, replace `--enforce-eager` with

```bash
--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8]}' \
--kernel-config '{"enable_jit_warmup":false}'
```

Each wave combines two prompts, two argument orders and both streaming modes.
Run three serial waves then five waves with eight clients. Client concurrency
does not guarantee a particular scheduler batch size. Temperature is zero,
thinking is disabled and batch invariance is off.

For each response, compare the checkpoint's `parse_assistant_response_ids`
on the saved IDs with the API's assembled argument strings decoded as JSON.
An exact match requires one lookup with text `x<parameter=lang>z` and lang
`en`. Compare token IDs before attributing differences to the parser.

## Official image baseline

Both rounds used `vllm/vllm-openai:qwen4` at build commit
`f247de72ba79b767ef778ec3b8ae042f77f56c13`. The first round mounted only
`vllm/parser/qwen3.py` and `vllm/parser/qwen4.py` from PR #74816 at
`65f6c85`. The second used the image's own parsers. Each cell reports
exact matches over 64 requests as generated / returned through the API.

| GPUs | Mode | PR parser | Stock |
| --- | --- | ---: | ---: |
| 4090 TP2 | Eager | 54 / 54 | 61 / 0 |
| 4090 TP2 | Decode graph | 56 / 56 | 64 / 0 |
| 5090 TP4 | Eager | 49 / 49 | 50 / 0 |
| 5090 TP4 | Decode graph | 49 / 49 | 50 / 0 |

Only 185 of 256 corresponding pairs had identical generated IDs.
For those pairs, the PR parser returned 162 exact answers and stock returned
zero. Independent generations can vary. These are targeted probes of literal
tag handling, not estimates of general tool-use quality.

## Source build on 2 × RTX 4090, TP2

I used upstream main at `69e14ee402c54f3d26c2be665f873d40aedbc462`.
This was a custom test image based on the official Qwen4 runtime above.
I removed the base vLLM package, installed the pinned Python sources and
rebuilt the native extensions with CMake 3.30.8, Ninja, Release,
`TORCH_CUDA_ARCH_LIST=8.9`, NVCC 13.2.86 and PyTorch 2.14.0+cu132.
The runtime used FlashInfer 0.7.7. This build targets the Python OpenAI
server on these GPUs. It skips the Hopper FA3 target and the Rust frontend.

- Local image ID `sha256:eb218ed7352c136fce85983e133adb1bf3d06e4c3e507d6c10447da4f44cbbc4`
- Core SHA-256 `a33002c7c2f5f5085f1ae24ee791989dcb24d2a9791db9b252f353e38db3077e`
- MoE SHA-256 `66ec84ea02ed349b660814ddf1ece77a8dd7345b0d1ce037737e341c9f71db47`

For each mode I started the server from this image without source mounts,
then restarted it with only `vllm/parser/qwen3.py` and `vllm/parser/qwen4.py`
mounted read-only from PR #74816 at `0bc4a24d0d12a96a2d49611ae8bac31889b8dcf5`.
I checked the file hashes against Git, verified the core and MoE hashes
across all groups and confirmed the server processes mapped the core,
MoE and FA2 libraries. FlashInfer used JIT compilation.

| Mode | Parser | Generated exact, serial | Generated exact, 8 concurrent | API exact | API matches generated arguments | Invalid streaming JSON |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Decode graph | main | 18/24 | 30/40 | 0/64 | 0/64 | 28/32 |
| Decode graph | PR | 18/24 | 30/40 | 48/64 | 64/64 | 0/32 |
| Eager | main | 18/24 | 30/40 | 0/64 | 0/64 | 25/32 |
| Eager | PR | 18/24 | 32/40 | 50/64 | 64/64 | 0/32 |

I paired responses by mode, concurrency, wave and identical request body.
Generated IDs matched in 60/64 graph pairs and 52/64 eager pairs.
Of these 112 pairs, 88 generated the target values (44 streaming and
44 non-streaming). The API returned those values in 0/88 on main
and 88/88 with the PR. For the other 24, the PR preserved the generated
values even though they differed from the prompt.

All 62 generation misses across 256 requests used the delimiter prompt
with text first. The model dropped the final `z` 45 times and inserted
a newline before it 17 times. The explicit JSON prompt generated the
target values in 128/128 requests. Batch invariance was off. The two
extra exact generations in the PR eager run do not establish a parser
effect on generation or identify a kernel regression.
