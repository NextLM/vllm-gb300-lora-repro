**GB300 data at rank 64 to 256 on a 120B hybrid model: +28% to +30% below the rank limit, -6% at full rank, outputs unchanged**

Thanks for this PR. Here is an end-to-end data point on different hardware and a larger model than the ones in the thread so far.

**Setup**

- 1x NVIDIA GB300 (SM103), aarch64, torch 2.14.0+cu130, triton 3.8.0
- Baseline: the wheel built from this PR's merge base (`c58be70`). PR arm: this PR's `vllm/` changes at `0f11ac2` applied to a copy of that package. I did not build the branch.
- `RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8`, text only, `--max-loras 16 --max-lora-rank 256`, CUDA graphs on
- 16 adapters loaded, on 192 linear modules each. The adapters are synthetic (seeded random weights, untrained), so this measures speed and output equality, not quality.
- 16 concurrent clients, 3,072 prompt / 512 output tokens, temperature 0, prefix caching off. 400 requests per run, all valid. Two runs per arm, servers in the order base, PR, PR, base.

**Throughput (requests/s, both runs)**

| Adapters loaded | Base | PR | Change | Inter-token p50 |
|---|---|---|---|---|
| 16 x rank 64 | 1.258, 1.244 | 1.629, 1.622 | **+30%** | 22.3 -> 17.0 ms |
| 16 x rank 128 | 1.252, 1.261 | 1.459, 1.459 | **+16%** | 22.4 -> 19.0 ms |
| 15 x rank 64 + 1 x rank 256 | 1.235, 1.248 | 1.586, 1.592 | **+28%** | 22.4 -> 17.5 ms |
| 16 x rank 256 (full rank) | 1.263, 1.249 | 1.176, 1.183 | **-6%** | 22.3 -> 23.6 ms |
| Base model, no adapter | 2.925, 2.970 | 2.934, 2.968 | 0% | 9.4 -> 9.4 ms |

So the gain holds here, including for pools where every adapter has the same rank below `--max-lora-rank`.

**Two things to flag**

1. **Full rank is about 6% slower here.** Both runs agree, and the base-model control did not move. That differs from the parity you measured after `b78de0f`. One guess, from your note on CUDA graph capture: the warm-up adapters have rank 8, so the captured graphs keep the rank-masked path, and `SINGLE_K_ITER` cannot apply at rank 256. I have not confirmed that. For context, our production adapters are rank 256 with `--max-lora-rank 256`, so the full-rank case is the one we'd hit.
2. **Four existing tests fail with the PR applied.** `tests/lora/test_layers.py::test_expand_packed_lora_with_missing_group` (all four cases) raises `AttributeError: 'MergedColumnParallelLinearWithLoRA' object has no attribute 'lora_a_ranks'` at `column_parallel_linear.py:370`. The test builds the layer with `__new__`, so the new attribute is never set. It passes on the base wheel. The rest of `test_punica_ops.py` and `test_layers.py` passes (4,447 passed; one other failure, `test_indexer_gate_applies_lora_with_fp32_base`, also fails on the base wheel on this GPU).

**Outputs**

With `--lora-split-k-reduction kernel`, 16 identical greedy requests (256 tokens, four prompts) gave one distinct output per prompt on both builds, and the output hashes match between base and PR for a rank-64 and a rank-256 adapter.

Scripts and per-request results: https://github.com/NextLM/vllm-gb300-lora-repro (`scripts/chain_pr69809.sh`, `results/SUMMARY.md`, runs named `rank-*`). Happy to rerun on a new commit.

<sub>AI assistance was used for the test runs and this draft; I reviewed the results.</sub>
