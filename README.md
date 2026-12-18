# Qwen4 GDN checkpoint measurements

[Review PR](https://github.com/ShuoRaa/vllm/pull/6) · [main 2f2c206f](https://github.com/vllm-project/vllm/commit/2f2c206f) · [Now c61b782e](https://github.com/ShuoRaa/vllm/commit/c61b782e)

The reports include the benchmark command and every native Serving Benchmark Result block, including slower runs. All paths in commands refer to the isolated test container. Each version used a separate output directory mounted at /out. The service used the same prebuilt native extensions (da61df22d) and JIT Triton kernels. Timings include client and server work.

## Retrieval

[Concurrency 1](text/5090-c1.md) · [Concurrency 4](text/5090-c4.md) · [Concurrency 8](text/5090-c8.md)

Three rounds per concurrency, 32 requests per round. Each dataset contains four groups of eight questions with shared records. The expected code for group g is LEMON-(410+g). The client rotated concurrency order (1/4/8, 4/8/1, 8/1/4), reset cache before each command and requested two warm-ups. Both versions answered 288/288 correctly.

## Reproduction

Run the server with the Qwen4-35B-A3B-FP8 checkpoint at /model. The test server was bound to loopback in an isolated network. Use the appropriate bounds for each test.

```bash
vllm serve /model --served-model-name qwen4 --host 127.0.0.1 --tensor-parallel-size 2 --seed 42 --enable-prefix-caching --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint --gdn-prefill-backend triton --max-model-len 8192 --max-num-seqs 16 --max-num-batched-tokens 8192 --skip-mm-profiling --no-enable-flashinfer-autotune --kv-cache-dtype bfloat16 --attention-config '{"indexer_kv_dtype":"fp8"}' --enforce-eager --kernel-config '{"enable_jit_warmup":false}' --trust-remote-code
```

For the length sweep use max-model-len 262145 and max-num-batched-tokens 16384. Run [make_inputs.py](make_inputs.py) in the benchmark container to generate the JSONL inputs. The cache reset endpoint was enabled for isolated testing. The length sweep resets cache at the start of each A/B/R triplet only. The commands in each report use the same filenames on both revisions.

The synthetic text sweep preserves the requested token counts. It uses repeated words to make the token boundaries reproducible. Its inputs differ from the offline token-ID tests. One output token measures prefill and request overhead. Zero ITL and TPOT values in single-token reports carry no decode information.

## Single-token length sweep

### RTX 5090

[CSV](5090.csv) · [2500-c1](length/5090-n2500-c1.md) · [2500-c16](length/5090-n2500-c16.md) · [4096-c1](length/5090-n4096-c1.md) · [20480-c1](length/5090-n20480-c1.md) · [32640-c1](length/5090-n32640-c1.md) · [65408-c1](length/5090-n65408-c1.md) · [118336-c1](length/5090-n118336-c1.md) · [130944-c1](length/5090-n130944-c1.md) · [262016-c1](length/5090-n262016-c1.md)

### RTX 4090

[CSV](4090.csv) · [2500-c1](length/4090-n2500-c1.md) · [2500-c16](length/4090-n2500-c16.md) · [4096-c1](length/4090-n4096-c1.md) · [20480-c1](length/4090-n20480-c1.md) · [32640-c1](length/4090-n32640-c1.md) · [65408-c1](length/4090-n65408-c1.md) · [118336-c1](length/4090-n118336-c1.md) · [130944-c1](length/4090-n130944-c1.md) · [262016-c1](length/4090-n262016-c1.md)
