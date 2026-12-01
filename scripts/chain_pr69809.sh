#!/bin/bash
# vLLM PR 69809 (per-adapter rank early-exit in the LoRA shrink/expand kernels) tested on GB300.
# Baseline: the vLLM wheel built from the PR's merge base (main at c58be7022), unmodified.
# PR arm: the PR's changes to vllm/ (head 0f11ac2c5) applied with patch(1) to an untouched copy of that wheel's
# package, loaded ahead of the installed wheel through PYTHONPATH. Nothing else differs between arms.
# Model: public Red Hat Nemotron Super FP8 checkpoint. Adapters: synthetic (seeded random, untrained) rank 64, 128
# and 256, always served with --max-loras 16 --max-lora-rank 256. Public synthetic prompts only.
cd $HOME/bench; source lib4.sh
export VLLM_BIN=$HOME/kv/venvbase/bin/vllm; export PATH=$HOME/kv/venvbase/bin:$PATH
export CPATH=$HOME/.local/share/uv/python/cpython-3.12.16-linux-aarch64-gnu/include/python3.12
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
unset VLLM_BATCH_INVARIANT KV_CAP_SPLITK KV_LORA_DET VLLM_TUNED_CONFIG_FOLDER PYTHONPATH
OVL=${OVL:-$HOME/kv/pr69809}
# Rerun on the later commit be2bfbe79: the same steps with a second patched copy, one arm per call, e.g.
#   OVL=$HOME/kv/pr69809b ./chain_pr69809.sh prb-1 pr atomic full
# in the order base-3, prb-1, prb-2, base-4 (atomic, full), then base-kernel-b and prb-kernel (kernel, probe).
mkdir -p private/runs/dprobe
load_names() { for n in "$@"; do
    curl -s -o /dev/null -w "$n load %{http_code} %{time_total}s\n" -X POST http://127.0.0.1:8000/v1/load_lora_adapter -H "Content-Type: application/json" \
      -d "{\"lora_name\":\"$n\",\"lora_path\":\"$HOME/bench/adapters/$n\"}" >> logs/chain4.log; done; }
unload_names() { for n in "$@"; do curl -s -o /dev/null -X POST http://127.0.0.1:8000/v1/unload_lora_adapter -H "Content-Type: application/json" -d "{\"lora_name\":\"$n\"}"; done; }
workload() { # label rounds names...
  l=$1; r=$2; shift 2
  load_names "$@"
  ./run_stream.sh _warm-$CUR-$l ctx 16 2 3072 64 "$@"; pkill -x nvidia-smi
  run $CUR-$l-w16 ctx 16 $r 3072 512 "$@"
  unload_names "$@"
}
arm() { # tag code(base|pr) reduction(atomic|kernel) full|probe
  CUR=rank-$1; SR=$HOME/bench/runs/$CUR; mkdir -p $SR; stop_server
  export EXTRA="--no-enable-prefix-caching --lora-split-k-reduction $3"
  if [ "$2" = pr ]; then PP=$OVL; else PP=; fi
  PYTHONPATH=$PP setsid nohup ./serve_y.sh 16 256 0.89 $SR > /dev/null 2>&1 &
  ok=0; for i in $(seq 1 240); do curl -sf http://127.0.0.1:8000/health > /dev/null && { ok=1; break; }; pgrep -u gb300 -x "VLLM::EngineCor" > /dev/null || [ $i -lt 24 ] || break; sleep 5; done
  if [ $ok = 1 ]; then
    date -u +%FT%T.%3NZ > $SR/serve-ready.txt; nvidia-smi --query-gpu=memory.used --format=csv,noheader > $SR/mem-at-ready.txt
    echo "code=$2 reduction=$3" > $SR/serve-env.txt; env | grep -E "^VLLM_|^KV_|^EXTRA" >> $SR/serve-env.txt
    PYTHONPATH=$PP python -c "import vllm; print('vllm package:', vllm.__file__, vllm.__version__)" >> $SR/serve-env.txt 2>/dev/null
    if [ "$4" = full ]; then
      workload r64x16 25 $(names cap-r64)
      workload r128x16 25 $(names cap-r128)
      workload r256x16 25 $(names cap-r256)
      workload r64x15-r256x1 25 $(seq -f "cap-r64-%02g" 1 15) cap-r256-01
      run $CUR-base-w16 ctx 16 12 3072 512 nemotron-super-vl-fp8
    else
      load_names cap-r64-01 cap-r256-01
      ./run_stream.sh _warm-$CUR ctx 16 2 3072 64 cap-r64-01 cap-r256-01; pkill -x nvidia-smi
      python3 $HOME/kv/dprobe.py private/runs/dprobe/$CUR.json 16 256 cap-r64-01 cap-r256-01 > private/runs/dprobe/$CUR.log 2>&1
    fi
    echo "$(date -u +%T) arm $1 done" >> logs/chain4.log
  else echo "$(date -u +%T) server failed: $1 $(grep -E "Error" $SR/vllm.log | tail -1 | cut -c1-160)" >> logs/chain4.log; fi
}
if [ -n "$1" ]; then arm "$@"; stop_server; exit; fi
echo "$(date -u +%T) chain_pr69809 start" >> logs/chain4.log
arm base-1 base atomic full
arm pr-1 pr atomic full
arm pr-2 pr atomic full
arm base-2 base atomic full
arm base-kernel base kernel probe
arm pr-kernel pr kernel probe
stop_server; echo "$(date -u +%T) chain_pr69809 finished" >> logs/chain4.log; echo done > logs/chain_pr69809.done
