# Mexican Spanish reader for LUTE

A Readlang-style reading tool for Apple Silicon Macs. Click a word in [LUTE v3](https://github.com/LuteOrg/lute-v3)
and its Oxford Spanish-English entry appears at once, followed by a short explanation from a local
Gemma 4 model prompted for Mexican Spanish. Press `t` or `Shift+T` to translate a sentence or a paragraph.

The model and the main dictionary run on the Mac. By default, rare words and names are also looked up in two online
dictionaries, one word at a time; you can turn that off (see [Privacy](#privacy)). DeepSeek, Google and OpenRouter
models are optional.

## How it works

- **LUTE** (port 5001) shows the book. `lute_launcher.py` adds a small script to the reading page that sends the
  clicked word together with its sentence.
- **The bridge** (`spanish_bridge.py`, FastAPI, port 8765) gathers what the dictionaries say, asks the model and streams
  its answer. Answers are cached in SQLite.
- **The model server** (`mlx_runner.py`, port 8080) runs Gemma 4 E4B with `mlx_lm`.
- `supervisor.py` starts, checks and stops all three. They listen on 127.0.0.1 only.

### Keeping a small model honest

A 4B model translates set phrases word by word: *el dedo del corazón* came out as "the heart finger" instead of
"middle finger". So the bridge does more than prompt it:

- **Set phrases** (`bridge/phrases.py`): each click checks whether the word belongs to an expression in that sentence, in
  any tense. Sources are Oxford, a local index built from Wiktionary, and `bridge/data/mx_idioms.json`.
- **Numbered meanings** (`bridge/evidence.py`): the model picks one of the dictionary meanings instead of writing freely.
- **Answer check** (`bridge/verify.py`): the answer is compared with the meaning it picked, and asked for again if they
  disagree. The card shows where it comes from, such as "✓ Oxford" or "AI guess". A ✓ means it matches a dictionary
  meaning, not that this meaning is certain to fit the sentence.
- **Translations:** hard words are checked afterwards, and the translation is replaced if it missed one.

There is also a writing page, "Write" in LUTE's menu (<http://localhost:5001/write>), that corrects a Spanish sentence and shows how a Mexican would say it.

## Run

You need an Apple Silicon Mac, Python 3.14, [uv](https://docs.astral.sh/uv/), the Oxford Spanish-English dictionary
turned on in the macOS Dictionary app, and `mlx-community/gemma-4-E4B-it-qat-4bit` in the Hugging Face cache.

```bash
uv venv .venv --python 3.14
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python lute_setup.py                  # sets up LUTE's dictionaries and adds a short sample text
.venv/bin/python tools/build_web_glossary.py    # downloads 21 MB once and builds the expression index (9 MB)
./start.sh                                      # then open http://localhost:5001
```

Quick checks that need no model and no network: `.venv/bin/python tests/evidence_check.py` and `tests/compose_check.py`.

Online models read their key from `DEEPSEEK_API_KEY`, `GEMINI_API_KEY` or `OPENROUTER_API_KEY`, or from the macOS Keychain.

## Privacy

- **Web dictionaries (on by default):** when a page opens, its rare words are looked up in the Diccionario de americanismos
  and its public names in Spanish Wikipedia. Only the single word or name is sent, never the sentence or the book.
  Answers are kept on the Mac. Turn it off at <http://127.0.0.1:8765/> or start with `BRIDGE_WEB=off ./start.sh`; with the
  local model, nothing then leaves the Mac.
- **Online models (off by default):** the chosen provider gets the word, its sentence, the neighbouring ones, the book title
  and the dictionary evidence, or what you type on the writing page.

## Sources

- Expression index: [doozan/spanish_data](https://github.com/doozan/spanish_data), from English Wiktionary (CC BY-SA 4.0) and
  [FrequencyWords](https://github.com/hermitdave/FrequencyWords) (CC BY-SA). It is built on your Mac, not included here.
- [Diccionario de americanismos](https://www.asale.org/damer) (ASALE), queried 5 seconds apart as its robots.txt asks, and
  [Spanish Wikipedia](https://es.wikipedia.org) (CC BY-SA 4.0).

## Not included

Book texts, the notes and training data made from them, and the evaluation scripts and results are left out because
they contain text from copyrighted novels. `tools/` works with books you supply yourself.
