Thanks for picking this up. Restoring the pre-#70197 skip under `VLLM_BATCH_INVARIANT=1` makes sense.

One question on the `--lora-split-k-reduction kernel` case: rather than ignoring the tuned shrink config entirely, could it keep the tuned block sizes and force `split_k=1`? On GB300 (Nemotron hybrid, 16 synthetic rank-256 adapters) that was repeatable at 1.58 requests/s, against 1.29 for `kernel` on default blocks and 1.63 for the full tuned config. Dropping the whole config would give up that gain for anyone using the flag.

One caution: in an earlier local test, combining the fixed-order reduction with tuned `block_m`/`block_n` ran Triton out of shared memory, so forcing `split_k=1` looks like the safer way to override. @jeejeelee may have a view, since #70197 documents the current precedence.

Happy to run the repro against your PR: https://github.com/NextLM/vllm-gb300-lora-repro

<sub>AI assistance was used to draft this; I reviewed it.</sub>
