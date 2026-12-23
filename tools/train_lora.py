#!/usr/bin/env python
"""QLoRA fine-tuning of the local Gemma 4 E4B (4-bit QAT weights) on data/training/mlx.

  .venv/bin/python -I tools/train_lora.py -c tools/lora_gemma.yaml          # full run
  .venv/bin/python -I tools/train_lora.py -c tools/lora_gemma.yaml --iters 20 --adapter-path /tmp/x   # smoke test

Exactly `mlx_lm lora` (any of its flags work), with one fix: prompts are rendered with
enable_thinking=False, as the app's mlx_lm.server renders them (--chat-template-args
'{"enable_thinking": false}'). Left alone, mlx-lm renders Gemma 4's system turn with a <|think|>
token, so the adapter would be trained on prompts the app never sends.

Use the result with:  MLX_ADAPTER=adapters/gemma4-mx ./start.sh
(stop the reader first: training needs the GPU and ~10 GB of memory).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.chdir(Path(__file__).resolve().parents[1])

from mlx_lm import tokenizer_utils as _tu  # noqa: E402

_apply = _tu.TokenizerWrapper.apply_chat_template


def _apply_without_thinking(self, *args, **kwargs):
    kwargs.setdefault("enable_thinking", False)
    return _apply(self, *args, **kwargs)


_tu.TokenizerWrapper.apply_chat_template = _apply_without_thinking

from mlx_lm import lora  # noqa: E402

if __name__ == "__main__":
    sys.argv = ["mlx_lm.lora", *sys.argv[1:]]
    lora.main()
