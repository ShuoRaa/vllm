# GDN shared-prefix serving benchmark

This compares main `c9d9a127` and the separate interface refactor `08db593f`. The upstream PR head `f540dd82` is a different revision. The two GPU pairs each produced 288 native reports covering 828 requests. The Markdown files contain the CLI output and commands. The CSV files contain per-run measurements and hashes of the input files.

The model was Qwen4-35B-A3B-FP8. Both revisions used mounted Python sources with the same native extensions from `da61df22d` and JIT Triton kernels in `vllm/vllm-openai:qwen4`. No full CUDA rebuild. The isolated container exposed no network ports. This reproduction command binds to loopback.

```sh
VLLM_SERVER_DEV_MODE=1 VLLM_BATCH_INVARIANT=0 OMP_NUM_THREADS=4 vllm serve /model --served-model-name qwen4 --host 127.0.0.1 --tensor-parallel-size 2 --seed 42 --enable-prompt-tokens-details --enable-prefix-caching --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint --gdn-prefill-backend triton --max-model-len 133120 --max-num-seqs 16 --max-num-batched-tokens 16384 --skip-mm-profiling --no-enable-flashinfer-autotune --kv-cache-dtype bfloat16 --attention-config '{"indexer_kv_dtype":"fp8"}' --enforce-eager --kernel-config '{"enable_jit_warmup":false}' --trust-remote-code
```

With the model mounted at `/model` and a fresh writable `/out`, run `python run.py` after the health endpoint is ready. For the 262,144-token input, restart with `--max-model-len 262145` and run `python run_xl.py` with a new output directory. The drivers call the vLLM CLI entry point for each report. Test requests use synthetic repeated text with one generated token, so TPOT and ITL are uninformative. The CSV hit count is the aggregate server counter delta for that batch. Concurrent requests can reuse a prefix within the first batch.

The main run preceded the refactor run on each machine. A, B and R use the same concurrency. A runs after a cache reset, B changes the suffix, and R repeats A. Each configuration ran three times. The first round includes any remaining cold-start costs.
