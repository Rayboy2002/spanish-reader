# Offline Mexican Spanish reader

A Readlang-style reading tool for Apple Silicon Macs. Click a word in [LUTE v3](https://github.com/LuteOrg/lute-v3)
and its Oxford Spanish-English entry appears at once, followed by a short explanation from a local
Gemma 4 model prompted for Mexican Spanish. Press `t` or `Shift+T` to translate a sentence or a paragraph.

By default everything runs on the Mac and nothing leaves it. DeepSeek, Google and OpenRouter models are optional.

## How it works

- **LUTE** (port 5001) shows the book. `lute_launcher.py` adds a small script to the reading page that sends the
  clicked word together with its sentence.
- **The bridge** (`spanish_bridge.py`, FastAPI, port 8765) looks the word up in the macOS Oxford dictionary, adds
  notes from a glossary of Mexican usage and from grammar rules, and streams the model's answer. Answers are cached in SQLite.
- **The model server** (`mlx_runner.py`, port 8080) runs Gemma 4 E4B with `mlx_lm`.
- `supervisor.py` starts, checks and stops all three. They listen on 127.0.0.1 only.

## Run

You need an Apple Silicon Mac, Python 3.14, [uv](https://docs.astral.sh/uv/), the Oxford Spanish-English dictionary
turned on in the macOS Dictionary app, and `mlx-community/gemma-4-E4B-it-qat-4bit` in the Hugging Face cache.

```bash
uv venv .venv --python 3.14
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python lute_setup.py   # sets up LUTE's dictionaries and adds a short sample text
./start.sh                       # then open http://localhost:5001
```

Online models read their key from `DEEPSEEK_API_KEY`, `GEMINI_API_KEY` or `OPENROUTER_API_KEY`, or from the macOS Keychain.

## Not included

Book texts, the notes and training data made from them, and the evaluation scripts and results are left out because
they contain text from copyrighted novels. `tools/` works with books you supply yourself.
