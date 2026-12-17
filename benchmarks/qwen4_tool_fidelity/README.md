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
