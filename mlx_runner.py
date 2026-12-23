"""Start mlx_lm.server in-process with an orphan guard and a prompt-cache fix.

Accepts exactly the same arguments as `mlx_lm.server`.

Prompt-cache fix (mlx-lm 0.32.x, Gemma 4): the server checkpoints the KV cache at the
end of the system message, which is what makes clicks fast. But when a finished
request's whole sequence is shorter than Gemma 4's 512-token sliding window, its cache
is "trimmable", and LRUPromptCache.insert_cache then deletes every prefix entry —
including that system checkpoint. The next request longer than 512 tokens can't trim
anything and re-prefills the full system prompt (+1 s). We keep system checkpoints out
of prefix pruning and evict them last. Two small method overrides, no files modified.
"""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from bridge.orphan_guard import start_orphan_guard  # noqa: E402

start_orphan_guard()


def _patch_prompt_cache() -> None:
    try:
        from mlx_lm.models import cache as C

        def pop_prefixes(self, model, tokens):
            values, current = [], self._trie[model]
            for i, tok in enumerate(tokens):
                v = current.get("__value__")
                if v is not None and getattr(v, "cache_type", "") != "system":
                    values.append((i, current.pop("__value__")))
                current = current[tok]
            return values

        def pop(self):
            for kind in self._ordering:          # assistant, user, then system last
                if self._lrus[kind]:
                    return self._lrus[kind].popleft()
            raise IndexError("pop from an empty prompt cache")

        C.PromptTrie.pop_prefixes = pop_prefixes
        C.LRUPromptCache.CacheOrder.pop = pop
    except Exception as e:  # internals changed: run unpatched
        print(f"[mlx_runner] prompt-cache patch skipped: {e}", flush=True)


if os.environ.get("MLX_PATCH_PROMPT_CACHE", "1") == "1":
    _patch_prompt_cache()

from mlx_lm.server import main  # noqa: E402

sys.argv = ["mlx_lm.server", *sys.argv[1:]]
main()
