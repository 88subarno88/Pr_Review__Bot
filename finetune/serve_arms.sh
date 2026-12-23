#!/bin/bash
# S18: serve one base size's ablation arms for the eval (docs/ablations.md).
#
#   finetune/serve_arms.sh 3b|1.5b|7b [ollama model]
#
# Runs llama.cpp's llama-server on :8099 with the GGUF that Ollama serves for
# qwen2.5-coder:<size> (Q4_K_M), or for the model given (the Q8_0 3B for the
# quantization arm), and every adapter of that size from finetune/gguf/s18/, none
# applied; each eval request turns on its own arm's adapter (eval/systems.py).
# LLAMA_SERVER is the llama-server binary (a llama.cpp CUDA release build); add its
# CUDA runtime folder to LD_LIBRARY_PATH if it ships separately.
set -euo pipefail
size=$1
model=${2:-qwen2.5-coder:$size}
root=$(cd "$(dirname "$0")/.." && pwd)
blob=$(curl -s localhost:11434/api/show -d "{\"model\":\"$model\"}" |
  python3 -c "import json,re,sys; print(re.search(r'^FROM (\S+)', json.load(sys.stdin)['modelfile'], re.M).group(1))")
loras=""
for arm in ref data-actionable data-changed r8 r32 attention size-25 size-50 base-1.5b base-7b; do
  case $arm in base-1.5b) s=1.5b ;; base-7b) s=7b ;; *) s=3b ;; esac
  [ "$s" = "$size" ] && loras="${loras:+$loras,}$root/finetune/gguf/s18/$arm.lora.gguf"
done
exec "${LLAMA_SERVER:-llama-server}" -m "$blob" --lora "$loras" --lora-init-without-apply \
  -ngl 99 -c 4096 -np 1 --port 8099 --host 127.0.0.1
