# Tonekey

**A small macOS translator between Ukrainian, Polish, English and German that runs on a local LLM.**
Type, paste or say a text, pick a tone, and the translation appears right away. Texts and speech never leave your Mac.

- **Four tones**: neutral, formal, casual or IT (the work chat of a software team, with its jargon).
- **Sentence by sentence**: what you type is translated at the end of each sentence, and only the new or changed part. A pasted text is translated as a whole.
- **Speech**: press the microphone and speak. The text is added and translated at every pause while the app keeps listening.
- **Made for IT texts**: terms such as `branch`, `merge` or `pull request` are meant to stay as they are, also in mixed-language sentences.
- **Private**: talks only to [Ollama](https://ollama.com) on your own computer. Cloud models are refused, and texts are neither saved nor logged.

## Requirements

- a Mac with Apple Silicon and macOS 15 or newer
- [Ollama](https://ollama.com), installed and running
- a `gemma4` model:

| RAM | Suggested model | Download |
|---|---|---|
| 24 GB or more | `gemma4:12b-mlx` | 7.7 GB |
| 16 GB | `gemma4:e4b-it-qat` | 6.1 GB |
| 8 GB | `gemma4:e2b-it-qat` | 4.3 GB |

```bash
ollama pull gemma4:12b-mlx
```

> **Tested models:** the prompts were written for and tested with `gemma4:12b-mlx` (the default) and
> `gemma4:26b-mlx`. The smaller ones are suggested by size only and may translate noticeably worse.
> Other model families are not tested, so the app does not list them.

For speech, the app offers to download one more model when you press the microphone for the first time:
[Parakeet TDT 0.6b v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), 2.5 GB. It is stored in
`~/Library/Application Support/Tonekey/speech`. This is the only thing the app gets from the internet.

## Install

Download the `.zip` from Releases, unpack it and move `Tonekey.app` to Applications.
The app is not signed with an Apple Developer ID, so macOS may block the first start. If it does,
allow it in System Settings → Privacy & Security.

Or build it yourself (Python 3.12):

```bash
python3.12 -m venv .venv
grep '^setuptools==' packaging/requirements.txt | .venv/bin/python -m pip install --require-hashes -r /dev/stdin
.venv/bin/python -m pip install --require-hashes --no-deps --no-build-isolation -r packaging/requirements.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
packaging/build.sh        # creates dist/Tonekey.app
```

This installs the same checked package versions as the released app. A plain `pip install -e .` would take the
newest ones instead.

## Use

1. Type or paste a text on the left, or press the microphone and speak; press it again to stop. The language is detected automatically, or choose it yourself.
2. Choose the target language and the tone.
3. If the text is about yourself, choose **he** or **she** as the author to get the right verb forms («надіслав» / «надіслала»). English and German do not need it.
4. Copy the result.

A warning below the translation means that an automatic check found a possible problem, such as a changed number or a lost link.
If Ollama is not running or no model is installed, the app says what to do.

Speech: macOS asks once whether Tonekey may use the microphone, and may ask again after an update. The sound
stays in memory and is not saved. IT terms said in Ukrainian are often misspelled in the text, so check them.
Record other people only with their consent.

Errors are logged to `~/Library/Logs/Tonekey.log`, without your texts.

## Development

```bash
.venv/bin/python -m llm_translator.app       # run without building
.venv/bin/python -m unittest discover -s tests
.venv/bin/python bench/run_bench.py          # translation quality, needs Ollama
.venv/bin/python bench/try_speech.py         # speech recognition in the terminal
```

Every pull request builds a snapshot app; a `v*` tag publishes a release.

## Disclaimer

Translations are made by a language model and can be wrong, even when they read well and no warning is shown.
Check anything important, and do not rely on them for legal, medical or financial texts.
The software is provided "as is", without warranty of any kind; you use it at your own risk. See [LICENSE](LICENSE).

## License

[PolyForm Noncommercial 1.0.0](LICENSE): you may use, change, fork and share Tonekey for noncommercial purposes,
as long as the license and its `Required Notice` line with the author's name stay with every copy.
Commercial use is not allowed without the author's permission.

A small part of `llm_translator/checks.py` comes from [GrammarLLM](https://github.com/whiteh4cker-tr/grammar-llm)
and stays under the MIT License; its notice is in [LICENSE](LICENSE).

The speech model is Parakeet TDT 0.6b v3 by NVIDIA, [converted for MLX](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3)
and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is not part of this repository or the app.
The licenses of the libraries inside the app are in `Tonekey.app/Contents/Resources/licenses`.
