Reran the same suite on `be2bfbe`: same GB300, same merge-base wheel, same adapters, two runs per arm in the order base, PR, PR, base. Base was rerun too, so each column pair is from one session.

| Adapters loaded | Base (req/s) | PR at `be2bfbe` (req/s) | Change | Change at `0f11ac2` |
|---|---|---|---|---|
| 16 x rank 64 | 1.231, 1.238 | 1.684, 1.687 | **+37%** | +30% |
| 16 x rank 128 | 1.262, 1.261 | 1.500, 1.487 | **+18%** | +16% |
| 15 x rank 64 + 1 x rank 256 | 1.256, 1.258 | 1.640, 1.635 | **+30%** | +28% |
| 16 x rank 256 (full rank) | 1.250, 1.259 | 1.230, 1.235 | **-2%** | -6% |
| Base model, no adapter | 2.928, 3.000 | 3.018, 2.934 | 0% | 0% |

**Full rank is close to parity but not quite even here: -2%, down from -6%.** The no-adapter control varies by about 2% between runs, so this is near the noise floor, but the full-rank runs do not overlap across either session. The gap is small, but both PR runs are below all four base runs from the two sessions (1.249 to 1.263), and inter-token p50 is 22.3 -> 22.8 ms.

- Tests: all four `test_expand_packed_lora_with_missing_group` cases pass now. Both files: 4,455 passed, 84 skipped; the one failure is `test_indexer_gate_applies_lora_with_fp32_base`, which also fails on the base wheel on this GPU.
- Outputs: with `--lora-split-k-reduction kernel`, output hashes still match between base and PR for a rank-64 and a rank-256 adapter.
- All 400 requests valid in every run. As before, the adapters are synthetic (seeded random, untrained), and the PR's `vllm/` changes are applied to a copy of the merge-base package rather than built.

Per-request results are in the same repo, runs named `rank-base-3`, `rank-base-4`, `rank-prb-*`: https://github.com/NextLM/vllm-gb300-lora-repro

<sub>AI assistance was used for the test runs and this draft; I reviewed the results.</sub>
