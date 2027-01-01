"""Benchmark translation quality and latency on local Ollama models.

Usage:
    python3 bench/run_bench.py                              # default model, no thinking
    python3 bench/run_bench.py --models gemma4:12b-mlx,gemma4:26b-mlx
    python3 bench/run_bench.py --think both                 # compare with and without thinking
    python3 bench/run_bench.py --dirs uk-pl,en-pl --limit 3 # quick look
    python3 bench/run_bench.py --input both --type sentences  # pasted against typed
    python3 bench/run_bench.py --score bench/results/<run>  # after filling in review.csv

Models up to 12b get the light prompt, bigger ones the full prompt (see prompts.py).

Each run writes two files to bench/results/<time>/:
- review.csv    for a person: fill the "score" column (2 good, 1 needs a small edit,
                0 wrong). Variants are shuffled and unnamed, so the rating is blind.
- results.jsonl which variant each row is, its latency and failed checks. Do not open
                it before rating.
They are saved after every variant and on Ctrl+C, so an interrupted run is not lost.

Cases live in bench/cases.jsonl: src, tgt, text, type, and optionally style, gender,
must / avoid (case-insensitive regular expressions). Many translations are correct, so
a failed check is a hint to look at, not a verdict; the score decides.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_translator.ollama_client import OllamaClient, OllamaError  # noqa: E402
from llm_translator.segments import split  # noqa: E402
from llm_translator.translator import TextTranslator, Translator  # noqa: E402

DEFAULT_MODEL = "gemma4:12b-mlx"
REVIEW_FIELDS = ["row", "direction", "style", "gender", "type", "source", "translation", "score", "comment"]


def load_cases(path: Path, dirs: set[str], limit: int, types: str = "") -> list[dict]:
    cases, taken = [], {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        case["case"] = number
        case["direction"] = f"{case['src']}-{case['tgt']}"
        case.setdefault("style", "neutral")
        case.setdefault("gender", None)
        if dirs and case["direction"] not in dirs or types not in case["type"]:
            continue
        taken[case["direction"]] = taken.get(case["direction"], 0) + 1
        if not limit or taken[case["direction"]] <= limit:
            cases.append(case)
    return cases


def expectation_problems(case: dict, output: str) -> list[str]:
    problems = [f"expected: {p}" for p in case.get("must", []) if not re.search(p, output, re.IGNORECASE)]
    problems += [f"unwanted: {p}" for p in case.get("avoid", []) if re.search(p, output, re.IGNORECASE)]
    return problems


def run_variant(
    client: OllamaClient, cases: list[dict], think: bool, typed: bool, variant: str, results: list[dict]
) -> None:
    """Append to `results` case by case, so the caller keeps what was done before an interruption."""
    translator = Translator(client)
    print(f"  prompt: {'light' if translator.light else 'full'}")
    client.warm_up()
    # Each prompt prefix is cached separately. Warm them all, so that latency is that
    # of a user who keeps typing, not of the first request after switching languages.
    for prefix in dict.fromkeys((c["src"], c["tgt"], c["style"], c["gender"]) for c in cases):
        translator.warm_up(*prefix)

    for case in cases:
        text_translator = TextTranslator(translator)  # a new one per case: nothing may come from its memory
        ends = list(itertools.accumulate(len(a) + len(b) for a, b in split(case["text"])))
        for end in ends if typed else ends[-1:]:  # the times are those of the last sentence
            result = text_translator.translate(
                case["text"][:end].rstrip(), case["src"], case["tgt"], case["style"], case["gender"], think
            )
        output, answer = result.text, result.answer
        problems = result.problems + expectation_problems(case, output)
        results.append({**case, "variant": variant, "translation": output, "raw": answer.raw, "problems": problems,
                        "done_reason": answer.done_reason, "thinking": answer.thinking, "tokens": answer.tokens,
                        "retried": result.retried,
                        "first_s": round(answer.first_s, 3), "total_s": round(answer.total_s, 3)})
        if problems:
            print(f"  ? [{case['direction']}, {case['style']}] {case['text']}\n    {output}\n    {'; '.join(problems)}")
        if result.retried:
            print(f"  retried [{case['direction']}] {case['text']}")
        if not output:
            print(f"    raw answer: {answer.raw!r}, stopped: {answer.done_reason}, tokens: {answer.tokens}, "
                  f"hidden thinking: {answer.thinking!r}")


def write_results(folder: Path, results: list[dict]) -> None:
    shuffled = results[:]
    random.shuffle(shuffled)
    shuffled.sort(key=lambda r: r["case"])  # stable: variants of one case stay together, in random order
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "review.csv").open("w", encoding="utf-8-sig", newline="") as review, \
            (folder / "results.jsonl").open("w", encoding="utf-8") as full:
        writer = csv.DictWriter(review, REVIEW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row, result in enumerate(shuffled, 1):
            result = {"row": row, **result}
            writer.writerow({**result, "source": result["text"]})
            full.write(json.dumps(result, ensure_ascii=False) + "\n")


def _groups(results: list[dict]) -> list[tuple[str, str, list[dict]]]:
    """(variant, direction, results), with a total per variant."""
    groups = []
    for variant in dict.fromkeys(r["variant"] for r in results):
        own = [r for r in results if r["variant"] == variant]
        for direction in dict.fromkeys(r["direction"] for r in own):
            groups.append((variant, direction, [r for r in own if r["direction"] == direction]))
        groups.append((variant, "all", own))
    return groups


def print_latency(results: list[dict]) -> None:
    print(f"\n{'variant':28} {'dir':6} {'checks ok':>9} {'first s':>8} {'avg s':>7} {'p95 s':>7}")
    for variant, direction, rows in _groups(results):
        total = sorted(r["total_s"] for r in rows)
        p95 = total[max(0, -(-len(total) * 95 // 100) - 1)]
        ok = f"{sum(not r['problems'] for r in rows)}/{len(rows)}"
        print(f"{variant:28} {direction:6} {ok:>9} {statistics.mean(r['first_s'] for r in rows):>8.2f} "
              f"{statistics.mean(total):>7.2f} {p95:>7.2f}")


def print_scores(folder: Path) -> None:
    text = (folder / "review.csv").read_text(encoding="utf-8-sig")
    # Numbers and Excel may save the file with ";" depending on the region.
    delimiter = max(",;\t", key=text.splitlines()[0].count)
    scores = {}
    for line in csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter):
        value = (line["score"] or "").strip()
        if value and value not in {"0", "1", "2"}:
            raise SystemExit(f"Row {line['row']}: score must be 0, 1 or 2, got {value!r}")
        if value:
            scores[int(line["row"])] = int(value)
    results = [json.loads(x) for x in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    print(f"{'variant':28} {'dir':6} {'rated':>7} {'good':>5} {'edit':>5} {'wrong':>5} {'good %':>7}")
    for variant, direction, rows in _groups(results):
        own = [scores[r["row"]] for r in rows if r["row"] in scores]
        share = f"{own.count(2) / len(own):.0%}" if own else "-"
        print(f"{variant:28} {direction:6} {f'{len(own)}/{len(rows)}':>7} {own.count(2):>5} {own.count(1):>5} "
              f"{own.count(0):>5} {share:>7}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark translation on local Ollama models")
    parser.add_argument("--models", default=DEFAULT_MODEL, help="comma-separated Ollama model names")
    parser.add_argument("--think", default="off", choices=["off", "on", "both"], help="hidden reasoning")
    parser.add_argument("--input", default="pasted", choices=["pasted", "typed", "both"],
                        help="the whole text at once, or sentence by sentence")
    parser.add_argument("--type", default="", help="only case types with this text, e.g. 'sentences' or 'IT'")
    parser.add_argument("--dirs", default="", help="only these directions, e.g. 'uk-pl,en-uk'")
    parser.add_argument("--limit", type=int, default=0, help="first N cases per direction (0 = all)")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--score", type=Path, metavar="DIR", help="summarize a rated review.csv and exit")
    args = parser.parse_args()

    if args.score:
        print_scores(args.score)
        return

    dirs = {d.strip() for d in args.dirs.split(",") if d.strip()}
    cases = load_cases(ROOT / "bench" / "cases.jsonl", dirs, args.limit, args.type)
    if not cases:
        raise SystemExit("No cases match --dirs and --type")
    modes = {"off": [False], "on": [True], "both": [False, True]}[args.think]
    inputs = {"pasted": [False], "typed": [True], "both": [False, True]}[args.input]

    results: list[dict] = []
    folder = ROOT / "bench" / "results" / time.strftime("%Y-%m-%d_%H-%M-%S")
    try:
        for model in [m.strip() for m in args.models.split(",") if m.strip()]:
            for think, typed in itertools.product(modes, inputs):
                variant = model + (" +think" if think else "") + (" typed" if typed else "")
                print(f"== {variant}: {len(cases)} cases")
                try:
                    run_variant(OllamaClient(model, args.url), cases, think, typed, variant, results)
                except (OllamaError, ValueError) as e:
                    print(f"  error, variant stopped: {e}")
                if results:
                    write_results(folder, results)
    except KeyboardInterrupt:
        print("\nInterrupted, keeping the finished cases")
        if results:
            write_results(folder, results)
    if not results:
        raise SystemExit(1)

    print_latency(results)
    print(f"\nRate the translations in {folder / 'review.csv'}, then run:\n"
          f"python3 bench/run_bench.py --score {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
