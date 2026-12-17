#!/bin/bash

set -euo pipefail

pyenv_name=evalchemy
python_bin="$(pyenv prefix "$pyenv_name")/bin/python"

"$python_bin" -m pip install -U pip setuptools wheel

# torch / torchvision / torchaudio は先に CUDA 12.8 で揃える
"$python_bin" -m pip install -U \
    --index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.10.0" \
    "torchvision==0.25.0" \
    "torchaudio==2.10.0"

# CUDA 12.8 環境では、vLLM 0.19.1 の generic wheel が libcudart.so.12 を使う
"$python_bin" -m pip install -U "vllm==0.19.1"

# Transformers 5 requires PEFT 0.18 or newer.
"$python_bin" -m pip install -U \
    "transformers==5.5.4" \
    "peft==0.19.1" \
    "sentence-transformers==5.6.0" \
    accelerate \
    sentencepiece

"$python_bin" -m pip install -e .
"$python_bin" -m pip install -e eval/chat_benchmarks/alpaca_eval
"$python_bin" -m pip install func_timeout  # to use LiveCodeBench

# Install the workspace's compatibility-patched harness when this repository is
# nested under lm-eval-exp. Fall back to an upstream clone for standalone use.
if [ -d ../lm-evaluation-harness ]; then
    lm_eval_dir=../lm-evaluation-harness
else
    lm_eval_dir=lm-evaluation-harness
    if [ ! -d "$lm_eval_dir" ]; then
        git clone --depth 1 https://github.com/EleutherAI/lm-evaluation-harness "$lm_eval_dir"
    fi
fi
"$python_bin" -m pip install -e "$lm_eval_dir"
