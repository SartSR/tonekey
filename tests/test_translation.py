"""Prompts, markers, checks, the Ollama client and the translator. No model needed."""

from __future__ import annotations

import itertools
import json
import re
import unittest
from pathlib import Path

from llm_translator import prompts
from llm_translator.checks import check, clean_output, protected_tokens
from llm_translator.markers import mask, unmask
from llm_translator.ollama_client import MAX_INVISIBLE_CHUNKS, OllamaClient, OllamaError, OllamaUnavailable
from llm_translator.translator import Translator
from tests.fake_ollama import FakeOllama

CASES = [json.loads(line) for line in
         (Path(__file__).parent.parent / "bench" / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
MESSAGES = [{"role": "user", "content": "Hi"}]
SMALL, BIG = "gemma4:12b-mlx", "gemma4:26b-mlx"


class Prompts(unittest.TestCase):
    def test_examples_pass_our_own_checks(self):
        for src, tgt in itertools.permutations(prompts.LANGUAGES, 2):
            for style, light in itertools.product(prompts.STYLES, (True, False)):
                messages = prompts.build_messages("x", src, tgt, style, None, light)
                for user, assistant in zip(messages[1:-1:2], messages[2:-1:2]):
                    source = user["content"].removeprefix("<text>\n").split("\n</text>")[0]
                    target = assistant["content"]
                    with self.subTest(source=source, target=target):
                        self.assertEqual(clean_output(target, source), target)
                        self.assertEqual(check(source, target, tgt), [])
                        self.assertCountEqual(re.findall(r"<x\d/>", source), re.findall(r"<x\d/>", target))

    def test_size_in_the_name_selects_the_prompt(self):
        light = {SMALL: True, BIG: False, "gemma4:e4b": True, "gemma4:latest": True, "m:70b": False, "m:1.5b": True}
        for model, expected in light.items():
            self.assertIs(prompts.is_light(model), expected, model)

    def test_full_prompt_only_adds_to_the_light_one(self):
        light = prompts.system_prompt("pl", "uk", light=True).splitlines()
        full = prompts.system_prompt("pl", "uk", light=False).splitlines()
        self.assertEqual([line for line in light if line not in full], [])
        self.assertEqual(len(full) - len(light), 2)

    def test_it_style_has_its_own_examples_and_keeps_slang(self):
        for light in (True, False):
            prompt = str(prompts.build_messages("x", "en", "uk", "it", None, light))
            self.assertIn("поклав прод", prompt)
            self.assertNotIn("Render IT slang", prompt)
            self.assertNotIn("поклав прод", str(prompts.build_messages("x", "en", "uk", "casual", None, light)))

    def test_wrong_settings_are_refused(self):
        for args in (("en", "en"), ("en", "fr"), ("en", "uk", "rude"), ("en", "uk", "neutral", "x")):
            with self.assertRaises(ValueError):
                prompts.build_messages("x", *args)

    def test_author_gender_only_where_verbs_show_it(self):
        for tgt, expected in (("pl", True), ("de", False)):
            self.assertIs("author is a woman" in prompts.system_prompt("uk", tgt, gender="f"), expected)

    def test_bench_cases_are_valid_and_not_in_the_prompt(self):
        examples = str(prompts.EXAMPLES + prompts.EXTRA_EXAMPLES + prompts.IT_EXAMPLES)
        for case in CASES:
            with self.subTest(case["text"]):
                prompts.build_messages(case["text"], case["src"], case["tgt"], case.get("style", "neutral"),
                                       case.get("gender"))
                for pattern in case.get("must", []) + case.get("avoid", []):
                    re.compile(pattern)
                self.assertNotIn(case["text"], examples)


class MarkersAndChecks(unittest.TestCase):
    def test_masking_hides_everything_protected_and_is_reversible(self):
        for case in CASES:
            masked, tokens = mask(case["text"])
            self.assertEqual(protected_tokens(masked), [])
            self.assertEqual(unmask(masked, tokens), case["text"])

    def test_masking_details(self):
        self.assertEqual(mask("@a b @a"), ("<x1/> b <x1/>", ["@a"]))
        self.assertEqual(mask("a <x1/> git push"), ("a <x1/> git push", []))
        self.assertEqual(mask("@a a@b.com", emails_only=True), ("@a <x1/>", ["a@b.com"]))

    def test_clean_output(self):
        for raw, source, expected in (
            ("Переклад українською: Привіт", "Hi", "Привіт"),
            ("Here is the translation:\nHi", "Привіт", "Hi"),
            ("Oto tłumaczenie na język polski: Cześć", "Hi", "Cześć"),
            ("<text>\nHi\n\nBye\n</text>", "a\n\nb", "Hi\n\nBye"),
            ('"Hi"', "Привіт", "Hi"),
            ("«А» і «Б»", "A and B", "«А» і «Б»"),
            ("Hier ist die Übersetzung: Hallo", "Hi", "Hallo"),
            ("Hi.", "Привіт", "Hi"),
            ("Hi.", "Привіт.", "Hi."),
        ):
            self.assertEqual(clean_output(raw, source), expected)

    def test_check(self):
        for source, output, tgt, expected in (
            ("1,250.50 USD", "1 250,50 дол", "uk", []),
            ("at 14:30", "о 15:30", "uk", ["number: 1430"]),
            ("о 14:30", "at 2:30 PM", "en", []),
            ("о 14:30", "at 2:30 AM", "en", ["number: 1430"]),
            ("um 14 Uhr", "at 2 p.m.", "en", []),
            ("о 09:00 і 00:15", "at 9 AM and 12:15 AM", "en", []),
            ("at 2 PM", "о 2 годині дня", "uk", []),
            ("run git merge main now", "запусти git злиття main", "uk", ["lost: git merge"]),
            ("Змердж бранч", "Merge the branch and I will", "en", []),
            ("Hello", "Это привет", "uk", ["language: Russian letters"]),
            ("Hello", "Привіт", "pl", ["language: Cyrillic left"]),
            ("Hello", "Hello", "uk", ["untranslated", "language: not Ukrainian"]),
            ("Це не готово", "Das ist noch nicht fertig", "de", []),
            ("Це не готово", "This is not ready", "de", ["language: looks like en"]),
            ("Це не готово", "Das ist noch nicht fertig", "en", ["language: looks like de"]),
            ("Hello", " ", "uk", ["empty"]),
        ):
            self.assertEqual(check(source, output, tgt), expected, output)
        self.assertIn("truncated", check("Hi you", "Привіт", "uk", "length"))


class Client(unittest.TestCase):
    def test_answer_and_thinking_switch(self):
        with FakeOllama(["При", "віт"]) as ollama:
            answer = OllamaClient(SMALL).complete(MESSAGES, 9)
            self.assertEqual((answer.raw, answer.done_reason), ("Привіт", "stop"))
            OllamaClient(SMALL).complete(MESSAGES, 9, think=True)
        self.assertEqual([r["think"] for r in ollama.requests], [False, True])
        self.assertGreater(ollama.requests[1]["options"]["num_predict"], 9)

    def test_think_field_is_dropped_once_rejected(self):
        with FakeOllama(["ok"]) as ollama:
            ollama.rejects_think = True
            client = OllamaClient(SMALL)
            client.complete(MESSAGES, 9)
            client.complete(MESSAGES, 9)
        self.assertEqual(["think" in r for r in ollama.requests], [True, False, False])

    def test_errors(self):
        with FakeOllama([{"error": "boom"}]):
            with self.assertRaisesRegex(OllamaError, "boom"):
                OllamaClient(SMALL).complete(MESSAGES, 9)
        with FakeOllama(["half", {"done": False}]):
            with self.assertRaises(OllamaError):
                OllamaClient(SMALL).complete(MESSAGES, 9)
        with FakeOllama() as ollama:
            ollama.down = True
            with self.assertRaises(OllamaUnavailable):
                OllamaClient(SMALL).complete(MESSAGES, 9)

    def test_cloud_models_are_refused(self):
        for name in ("x:cloud", "gpt-oss:120b-cloud"):
            with self.assertRaises(ValueError):
                OllamaClient(name)

    def test_endless_invisible_answer_is_cut_but_thinking_is_not(self):
        with FakeOllama([""] * 500):
            self.assertEqual(OllamaClient(SMALL).complete(MESSAGES, 9).raw, "")
        thinking = [{"message": {"content": "", "thinking": "hm"}}] * (MAX_INVISIBLE_CHUNKS * 2)
        with FakeOllama([*thinking, "ok"]):
            self.assertEqual(OllamaClient(SMALL).complete(MESSAGES, 9).raw, "ok")


class Translating(unittest.TestCase):
    def test_email_never_reaches_the_model(self):
        for model in (SMALL, BIG):
            with FakeOllama(["Напиши на <x1/>"]) as ollama:
                result = Translator(OllamaClient(model)).translate("Napisz na pomoc@example.com", "pl", "uk")
            self.assertEqual((result.text, result.problems, result.retried), ("Напиши на pomoc@example.com", [], False))
            self.assertNotIn("pomoc@", json.dumps(ollama.requests))

    def test_light_prompt_lists_the_rest(self):
        with FakeOllama(["Напиши @marek на <x1/>"]) as ollama:
            Translator(OllamaClient(SMALL)).translate("Napisz do @marek na pomoc@example.com", "pl", "uk")
        self.assertTrue(ollama.requests[0]["messages"][-1]["content"].endswith("Copy exactly:\n<x1/>\n@marek"))

    def test_one_retry_that_names_the_problem(self):
        with FakeOllama(["Напиши на пошту"], ["Напиши на <x1/>"]) as ollama:
            result = Translator(OllamaClient(BIG)).translate("Napisz na pomoc@example.com", "pl", "uk")
        self.assertEqual((result.text, result.retried), ("Напиши на pomoc@example.com", True))
        self.assertIn("lost: <x1/>", ollama.requests[1]["messages"][-1]["content"])
        with FakeOllama([""]) as ollama:
            result = Translator(OllamaClient(BIG)).translate("Cześć", "pl", "uk")
        self.assertEqual((result.problems, len(ollama.requests)), (["empty"], 2))

    def test_nothing_to_translate(self):
        with FakeOllama() as ollama:
            result = Translator(OllamaClient(SMALL)).translate("https://a.b/c 42", "pl", "uk")
        self.assertEqual((result.text, ollama.requests), ("https://a.b/c 42", []))

    def test_growing_text_never_shows_markers(self):
        shown = []
        with FakeOllama(["Напиши ", "на <", "x1", "/>", " завтра"]):
            Translator(OllamaClient(SMALL)).translate("Napisz na a@b.com jutro", "pl", "uk", on_text=shown.append)
        self.assertEqual(shown[-1], "Напиши на a@b.com завтра")
        self.assertFalse([text for text in shown if "<" in text])


if __name__ == "__main__":
    unittest.main()
