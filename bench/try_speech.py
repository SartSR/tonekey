"""Trial: speak, see the recognized text and its translation in the terminal.

Usage:
    python3 bench/try_speech.py --download       # once: get the speech model (2.5 GB)
    python3 bench/try_speech.py                  # translate to English
    python3 bench/try_speech.py --tgt pl --style it
    python3 bench/try_speech.py --no-translation # recognition only, Ollama is not needed

It uses the same code as the app (llm_translator/speech.py). Every pause in the speech
gives a line of text. Ctrl+C quits. The sound stays in memory and is never saved or sent.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_translator import lang, speech  # noqa: E402
from llm_translator.app import choose_target  # noqa: E402
from llm_translator.ollama_client import OllamaClient, OllamaError  # noqa: E402
from llm_translator.prompts import LANGUAGES, STYLES  # noqa: E402
from llm_translator.translator import TextTranslator, Translator  # noqa: E402


def load_recognizer(folder: Path):
    """As in the app, but shows the time."""
    recognize = speech.load_recognizer(folder)

    def timed(blocks: list) -> str:
        start = time.perf_counter()
        text = recognize(blocks)
        print(f"\n[{time.perf_counter() - start:.2f} s for {len(blocks) * speech.BLOCK_S:.1f} s of speech]")
        return text

    return timed


def main() -> None:
    parser = argparse.ArgumentParser(description="Speak, see the text and its translation")
    parser.add_argument("--download", action="store_true", help="get the speech model and exit")
    parser.add_argument("--tgt", default="en", choices=list(LANGUAGES))
    parser.add_argument("--style", default="neutral", choices=STYLES)
    parser.add_argument("--model", default="gemma4:12b-mlx", help="Ollama model for the translation")
    parser.add_argument("--no-translation", action="store_true")
    args = parser.parse_args()

    translator = None if args.no_translation else TextTranslator(Translator(OllamaClient(args.model)))
    previous = None
    ended = threading.Event()

    def show(text: str) -> None:
        nonlocal previous
        src = lang.detect(text, previous)
        print(f"{src}: {text}")
        if src not in LANGUAGES or translator is None:
            return
        previous = src
        tgt = choose_target(src, args.tgt, None)
        start = time.perf_counter()
        try:
            result = translator.translate(text, src, tgt, args.style)
            print(f"{tgt}: {result.text} [{time.perf_counter() - start:.2f} s]")
        except OllamaError as e:
            print(f"translation failed: {e}")

    def receive(event: dict) -> None:
        if event["state"] == "text":
            show(event["text"])
        elif event["state"] == "downloading":
            print(f"\r{event['progress']:.0%}", end="", flush=True)
        elif event["state"] == "missing":
            print("No speech model yet. Run once with --download (2.5 GB).")
            ended.set()
        else:
            print(event.get("message") or ("Listening, Ctrl+C to quit" if event["state"] == "listening" else ""))
            if event["state"] == "idle":
                ended.set()

    listener = speech.Speech(receive, load=load_recognizer)
    if args.download:
        listener.download()
        return
    listener.start()
    try:
        ended.wait()
    except KeyboardInterrupt:
        listener.stop()
        ended.wait(10)


if __name__ == "__main__":
    main()
