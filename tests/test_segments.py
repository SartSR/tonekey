"""Splitting into sentences and translating only the new ones. No model needed."""

from __future__ import annotations

import json
import unittest

from llm_translator.ollama_client import Cancel, Cancelled, OllamaClient
from llm_translator.segments import split
from llm_translator.translator import TextTranslator, Translator
from tests.fake_ollama import FakeOllama
from tests.test_translation import BIG, CASES, SMALL


def sentences(text: str) -> list[str]:
    return [sentence for sentence, _ in split(text)]


def asked(ollama: FakeOllama) -> list[str]:
    """The sentence each request was about."""
    return [r["messages"][-1]["content"].split("\n")[1] for r in ollama.requests]


class Split(unittest.TestCase):
    def test_nothing_is_lost(self):
        for text in [c["text"] for c in CASES] + ["", " ", "a.\n\n\nb", "\n a. b! \n", "...", "a?! (b.) c"]:
            self.assertEqual("".join(a + b for a, b in split(text)), text)

    def test_sentences(self):
        for text, expected in (
            ("Привіт! як справи? все ок. так", ["Привіт!", "як справи?", "все ок.", "так"]),
            ("One…  Two.\nThree\n\n- four", ["One…", "Two.", "Three", "- four"]),
            ("He said «Stop.» Then left.", ["He said «Stop.»", "Then left."]),
            ("Mr. Smith, ul. Długa 5, np. dziś. Tak.", ["Mr. Smith, ul. Długa 5, np. dziś.", "Tak."]),
            ("логи, код і т. д. лежать тут", ["логи, код і т. д. лежать тут"]),
            ("1. Перше. 2. Друге.", ["1. Перше.", "2. Друге."]),
            ("v1.2.3 is at https://a.b/c.d now", ["v1.2.3 is at https://a.b/c.d now"]),
            ("Run `echo a. b` now", ["Run `echo a. b` now"]),
        ):
            self.assertEqual(sentences(text), expected)


class BySentence(unittest.TestCase):
    def translator(self, model: str = SMALL) -> TextTranslator:
        return TextTranslator(Translator(OllamaClient(model)))

    def test_typing_on_translates_only_the_new_sentence(self):
        t = self.translator()
        with FakeOllama(["Jeden."], ["Dwa."], ["Trzy."], ["Cztery."]) as ollama:
            for text in ("One.", "One. Two.", "One. Two.\n\nThree."):
                t.translate(text, "en", "pl")
            result = t.translate("One. Two.\n\nThree. Four.", "en", "pl")
        self.assertEqual(asked(ollama), ["One.", "Two.", "Three.", "Four."])
        self.assertEqual(result.text, "Jeden. Dwa.\n\nTrzy. Cztery.")

    def test_editing_one_sentence_keeps_the_others_on_screen(self):
        t, shown = self.translator(), []
        with FakeOllama(["Raz. Dwa. Trzy."], ["Dru", "gi."]) as ollama:
            t.translate("One. Two. Three.", "en", "pl")
            result = t.translate("One. Second. Three.", "en", "pl", on_text=shown.append)
        self.assertEqual(asked(ollama), ["One. Two. Three.", "Second."])
        self.assertEqual((shown[0], shown[-1], result.text), ("Raz. Trzy.", "Raz. Drugi. Trzy.", "Raz. Drugi. Trzy."))

    def test_the_model_sees_two_sentences_before(self):
        with FakeOllama(["Raz. Dwa. Trzy."], ["Cztery."]) as ollama:
            t = self.translator()
            t.translate("One. Two. Three.", "en", "pl")
            t.translate("One. Two. Three. Four.", "en", "pl")
        turns = [m["content"] for m in ollama.requests[1]["messages"][-5:]]
        self.assertEqual(turns, ["<text>\nTwo.\n</text>", "Dwa.", "<text>\nThree.\n</text>", "Trzy.",
                                 "<text>\nFour.\n</text>"])
        self.assertNotIn("One.", json.dumps(ollama.requests[1]))

    def test_a_pasted_text_is_translated_as_a_whole(self):
        with FakeOllama(["A. B.\n\nC."]) as ollama:
            result = self.translator().translate("One. Two.\n\nThree.", "en", "pl")
        self.assertEqual((result.text, len(ollama.requests)), ("A. B.\n\nC.", 1))
        self.assertIn("One. Two.\n\nThree.", ollama.requests[0]["messages"][-1]["content"])

    def test_sentences_joined_by_the_model_stay_one_piece(self):
        t = self.translator()
        with FakeOllama(["A i B."], ["C."], ["X i B."]) as ollama:
            t.translate("One. Two.", "en", "pl")
            self.assertEqual(t.translate("One. Two. Three.", "en", "pl").text, "A i B. C.")
            self.assertEqual(t.translate("Once. Two. Three.", "en", "pl").text, "X i B. C.")
        self.assertEqual(asked(ollama), ["One. Two.", "Three.", "Once. Two."])

    def test_emails_in_the_context_stay_hidden(self):
        for model in (SMALL, BIG):
            with FakeOllama(["Napisz na <x1/>."], ["Dobrze."]) as ollama:
                t = self.translator(model)
                t.translate("Write to ann@example.com.", "en", "pl")
                result = t.translate("Write to ann@example.com. Fine.", "en", "pl")
            self.assertEqual(result.text, "Napisz na ann@example.com. Dobrze.")
            self.assertNotIn("ann@", json.dumps(ollama.requests))

    def test_other_settings_translate_everything_again(self):
        t = self.translator()
        with FakeOllama(["A. B."]) as ollama:
            t.translate("One. Two.", "en", "pl")
            t.translate("One. Two.", "en", "pl", "it")
            t.translate("One. Two.", "en", "pl", "it", "f")
        self.assertEqual(asked(ollama), ["One. Two."] * 3)

    def test_sentences_of_another_text_are_forgotten(self):
        t = self.translator()
        with FakeOllama(["A."], ["B."], ["C."]) as ollama:
            t.translate("One.", "en", "pl")
            t.translate("Two.", "en", "pl")
            t.translate("One.", "en", "pl")
        self.assertEqual(asked(ollama), ["One.", "Two.", "One."])

    def test_finished_sentences_survive_cancelling(self):
        t, cancel = self.translator(), Cancel()

        def stop_at_second(text: str) -> None:
            if "B" in text:
                cancel.cancel()

        with FakeOllama(["A."], ["B", "b."], ["B."]) as ollama:
            ollama.delay = 0.05  # otherwise the answer is complete before it can be cancelled
            t.translate("One.", "en", "pl")
            with self.assertRaises(Cancelled):
                t.translate("One. Two.", "en", "pl", on_text=stop_at_second, cancel=cancel)
            self.assertEqual(t.translate("One. Two.", "en", "pl").text, "A. B.")
        self.assertEqual(asked(ollama), ["One.", "Two.", "Two."])

    def test_problems_are_collected_and_empty_answers_are_not_remembered(self):
        t = self.translator()
        with FakeOllama(["Jeden."], [""], [""], ["Dwa."]) as ollama:
            t.translate("One.", "en", "pl")
            result = t.translate("One. Two.", "en", "pl")
            self.assertEqual((result.text, result.problems), ("Jeden.", ["empty"]))
            result = t.translate("One. Two.", "en", "pl")
        self.assertEqual((result.text, result.problems), ("Jeden. Dwa.", []))
        self.assertEqual(asked(ollama), ["One.", "Two.", "Two.", "Two."])


if __name__ == "__main__":
    unittest.main()
