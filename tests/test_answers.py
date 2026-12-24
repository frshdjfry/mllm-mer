"""Tests of reading one answer (answers.py). The rules are in docs/results-table.md."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from answers import read_answer, read_failure  # noqa: E402

# Three real answers of 2026-12-19, changed only where something could identify a song, a
# person or a project: IDs, the prompt, the reasoning, Google's signature and the audio address.
# 1 and 2: Gemini 4 Neon, inside a code block. 3: Qwen 3.8 Omni Flash, with reasoning.
REAL = [json.loads(line) for line in (REPO / "tests/fixtures/answers_2026-12-19.jsonl").read_text().splitlines()]
# Two real GPT-6.3 Astra answers of 2026-12-20 (batch output lines). Only the IDs are changed.
REAL_GPT = [json.loads(line) for line in (REPO / "tests/fixtures/answers_2026-12-20_gpt.jsonl").read_text().splitlines()]
# Three real Music Flamingo 2601 answers of 2026-12-24. Only the songs' IDs are changed.
REAL_FLAMINGO = [json.loads(line) for line in
                 (REPO / "tests/fixtures/answers_2026-12-24_music_flamingo.jsonl").read_text().splitlines()]
GEMS = ["wonder", "transcendence", "tenderness", "peacefulness", "nostalgia", "joyful_activation", "power", "sadness", "tension"]
JOY = {"joy": "number"}


def line(text: str, finish_reason: str = "STOP", **others) -> dict:
    """A line of raw_output.jsonl with this answer."""
    return {"custom_id": "a__p__t1", "response": {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish_reason}]}, **others}


def gpt_line(text: str = "", status: str = "completed", **body) -> dict:
    """A line of a GPT batch's output with this answer."""
    message = {"type": "message", "phase": "final_answer", "content": [{"type": "output_text", "text": text}]}
    return {"custom_id": "a__p__t1", "error": None, "response": {
        "status_code": 200, "body": {"status": status, "error": None, "output": [message], **body}}}


class RealAnswersTest(unittest.TestCase):
    def test_values_labels_and_repairs(self) -> None:
        schema = dict.fromkeys(GEMS, "number")
        answers = [read_answer(real, schema) for real in REAL]
        self.assertEqual([(a.result, a.repairs, a.note) for a in answers],
                         [("ok", "code_block", ""), ("ok", "code_block", ""), ("ok", "none", "")])
        self.assertEqual([list(a.values.values()) for a in answers], [
            [55, 45, 35, 20, 45, 25, 60, 25, 40], [40, 25, 22, 15, 58, 68, 48, 8, 12], [78, 72, 12, 8, 18, 45, 92, 25, 85]])
        self.assertTrue(answers[0].raw_answer.startswith("```json"))  # kept as the model wrote it

    def test_what_each_vendor_puts_elsewhere(self) -> None:
        gemini, _, qwen = [read_answer(real, JOY) for real in REAL]
        self.assertEqual((gemini.reasoning, qwen.reasoning), ("<a summary of the reasoning>", "<the reasoning>"))
        self.assertNotIn("reasoning", gemini.raw_answer)
        self.assertEqual((gemini.model_served, qwen.model_served), ("gemini-4-neon", "qwen3.8-omni-flash"))
        self.assertEqual((gemini.finish_reason, qwen.finish_reason), ("STOP", "stop"))
        # Qwen reports 682 tokens of output, of which 593 are reasoning. Gemini counts them apart.
        self.assertEqual((qwen.input_tokens, qwen.output_tokens, qwen.reasoning_tokens), (782, 89, 593))
        self.assertEqual((gemini.input_tokens, gemini.output_tokens, gemini.reasoning_tokens), (2452, 98, 893))


    def test_gpt(self) -> None:
        first, second = [read_answer(real, dict.fromkeys(GEMS, "number")) for real in REAL_GPT]
        self.assertEqual([(a.result, a.repairs, a.note, a.finish_reason, a.model_served) for a in (first, second)],
                         [("ok", "none", "", "completed", "gpt-6.3-astra")] * 2)
        self.assertEqual(list(first.values.values()), [8, 5, 3, 12, 20, 80, 65, 1, 16])
        self.assertEqual((first.input_tokens, first.output_tokens, first.reasoning_tokens, first.reasoning), (1120, 52, 0, ""))

    def test_music_flamingo_writes_a_python_dictionary(self) -> None:
        answers = [read_answer(real, dict.fromkeys(GEMS, "number")) for real in REAL_FLAMINGO]
        self.assertEqual([(a.result, a.repairs, a.note, a.finish_reason) for a in answers], [("ok", "python_dict", "", "STOP")] * 3)
        self.assertEqual([list(a.values.values()) for a in answers], [
            [20, 10, 10, 20, 10, 50, 30, 0, 10], [70, 60, 30, 40, 20, 10, 50, 10, 30], [70, 60, 40, 60, 50, 50, 40, 30, 20]])
        self.assertTrue(answers[0].raw_answer.startswith("{'wonder': 20"))  # kept as the model wrote it
        self.assertEqual((answers[0].input_tokens, answers[0].output_tokens, answers[0].reasoning_tokens), (1412, 76, None))


class LabelTest(unittest.TestCase):
    def check(self, text: str, result: str, note: str = "", repairs: str = "none", schema: dict | None = None,
              finish_reason: str = "STOP"):
        answer = read_answer(line(text, finish_reason), schema or JOY)
        self.assertEqual((answer.result, answer.note, answer.repairs), (result, note, repairs), text)
        self.assertEqual(answer.raw_answer, text)
        return answer

    def test_a_code_block_and_a_list_of_one(self) -> None:
        for text, repairs in (('{"joy": 7}', "none"), (' \n{"joy": 7}\n', "none"), ('```json\n{"joy": 7}\n```', "code_block"),
                              ('```\n{"joy": 7}\n```\n', "code_block"), ('[{"joy": 7}]', "list"),
                              ('```json\n[{"joy": 7}]\n```', "code_block+list")):
            self.assertEqual(self.check(text, "ok", repairs=repairs).values, {"joy": 7})

    def test_empty(self) -> None:
        self.check("", "empty", "no text")
        self.check(" \n", "empty", "no text")
        self.check("[]", "empty", "[]")
        self.check("{}", "empty", "{}")
        self.check("```json\n{}\n```", "empty", "{}", "code_block")
        self.check("", "empty", "no text; stopped because: OTHER", finish_reason="OTHER")

    def test_reasoning_is_never_read_as_the_answer(self) -> None:
        thought = line("")
        thought["response"]["candidates"][0]["content"]["parts"] = [{"text": '{"joy": 7}', "thought": True}]
        answer = read_answer(thought, JOY)
        self.assertEqual((answer.result, answer.values, answer.reasoning), ("empty", {}, '{"joy": 7}'))

    def test_incomplete(self) -> None:
        both = {"joy": "number", "power": "number"}
        self.assertEqual(self.check('{"joy": 7}', "incomplete", "missing: power", schema=both).values, {"joy": 7})

    def test_a_field_name_with_other_spaces_hyphens_or_capitals(self) -> None:
        schema = {"joyful_activation": "number"}
        for name in ("joyful activation", "joyful-activation", "Joyful Activation", " joyful_activation "):
            answer = self.check(json.dumps({name: 7}), "ok", repairs="field_name", schema=schema)
            self.assertEqual((answer.values, answer.extra_fields), ({"joyful_activation": 7}, {}))
            self.assertIn(name, answer.raw_answer)
        self.check('```json\n[{"joyful activation": 7}]\n```', "ok", repairs="code_block+list+field_name", schema=schema)
        self.check('{"joyful activation": "7"}', "incomplete", 'wrong type: joyful_activation ("7")', "field_name", schema)

    def test_a_python_dictionary(self) -> None:
        for text, repairs in (("{'joy': 7}", "python_dict"), ('{"joy": 7,}', "python_dict"), ("[{'joy': 7}]", "python_dict+list"),
                              ("```python\n{'joy': 7}\n```", "code_block+python_dict"), ("{'Joy': 7}", "python_dict+field_name")):
            self.assertEqual(self.check(text, "ok", repairs=repairs).values, {"joy": 7})
        for text, kind, value in (("{'joy': -1.5}", "number", -1.5), ("{'joy': True}", "boolean", True),
                                  ("{'joy': \"it's \\d\"}", "string", "it's \\d")):
            self.assertEqual(self.check(text, "ok", repairs="python_dict", schema={"joy": kind}).values, {"joy": value})
        # The other rules hold as for JSON.
        self.check("{'joy': '7'}", "incomplete", 'wrong type: joy ("7")', "python_dict")
        self.check("{'joy': None}", "incomplete", "wrong type: joy (null)", "python_dict")
        self.check("{'joy': 7, 'joy': 8}", "unexpected", "given more than once: joy")
        self.check("[{'joy': 7}, {'joy': 8}]", "unexpected", "a list of 2, not one answer", "python_dict")

    def test_other_python_is_not_read(self) -> None:
        for text in ("{'joy': 7} I hope this helps!", "Ratings: {'joy': 7}", "{'joy': 7}  # happy", "{'joy': 7", "{'joy': 3 + 4}",
                     "{'joy': int('7')}", "{'joy': nan}", "{'joy': (7,)}", "{'joy': {7}}", "{'joy': 7j}", "{'joy': b'7'}", "{1: 7}",
                     "{'joy', 7}", "{**{'joy': 7}}", "['joy', 7]", "[7,]", "{'a':" * 100_000 + "}" * 100_000):
            self.assertEqual(self.check(text, "unexpected", "not JSON, or other text around it").values, {})

    def test_other_names_are_not_guessed(self) -> None:
        missing, schema = "missing: joyful_activation", {"joyful_activation": "number"}
        for text in ('{"joy": 7}', '{"joyfulactivation": 7}', '{"joyful activation": 7, "Joyful_activation": 8}'):
            answer = self.check(text, "incomplete", missing, schema=schema)
            self.assertEqual((answer.values, answer.extra_fields), ({}, json.loads(text)))
        both = self.check('{"joyful_activation": 7, "joyful activation": 8}', "ok", schema=schema)
        self.assertEqual((both.values, both.extra_fields), ({"joyful_activation": 7}, {"joyful activation": 8}))
        # Two of our own names that differ only in this way: which was meant?
        self.check('{"A b": 7}', "incomplete", "missing: a_b, a-b", schema={"a_b": "number", "a-b": "number"})

    def test_types(self) -> None:
        for kind, right, wrong in (("number", ["7", "7.5", "-1"], ['"71"', "null", "true", "1e999", "[7]"]),
                                   ("integer", ["7", "7.0"], ["7.5", '"7"', "false"]),
                                   ("string", ['"a"', '""'], ["7", "null"]), ("boolean", ["true"], ["1", '"true"'])):
            for value in right:
                self.check(f'{{"joy": {value}}}', "ok", schema={"joy": kind})
            for value in wrong:
                self.assertEqual(read_answer(line(f'{{"joy": {value}}}'), {"joy": kind}).result, "incomplete", (kind, value))
        # Kept as the model gave it, not converted.
        self.assertEqual(self.check('{"joy": "71"}', "incomplete", 'wrong type: joy ("71")').values, {"joy": "71"})

    def test_extra_fields_do_not_make_an_answer_fail(self) -> None:
        self.assertEqual(self.check('{"joy": 7, "file_id": "guess"}', "ok").extra_fields, {"file_id": "guess"})

    def test_anything_else_is_unexpected_and_not_rescued(self) -> None:
        around = "not JSON, or other text around it"
        for text, note in (('Here are my ratings:\n```json\n{"joy": 7}\n```', around), ('{"joy": 7} I hope this helps!', around),
                           ("I would say 7.", around), ('{"joy": 7', around), ('{"joy": NaN}', "NaN is not JSON"),
                           ('[{"joy": 7}, {"joy": 8}]', "a list of 2, not one answer"),
                           ('{"joy": 7, "joy": 8}', "given more than once: joy"),
                           ("7", "JSON, but not an object with fields")):
            self.assertEqual(self.check(text, "unexpected", note).values, {})

    def test_a_model_that_repeats_a_bracket(self) -> None:
        for text in ("[" * 100_000, '{"a":' * 100_000):
            self.check(text, "cut_off", "Length limit reached (MAX_TOKENS)", finish_reason="MAX_TOKENS")
            self.check(text, "unexpected", "too many brackets inside each other to read")

    def test_cut_off_at_the_length_limit(self) -> None:
        for reason in ("MAX_TOKENS", "length"):
            for text in ('{"joy": ', ""):
                self.check(text, "cut_off", f"Length limit reached ({reason})", finish_reason=reason)
            self.check('{"joy": 7}', "ok", finish_reason=reason)  # everything asked for is there


class FailedRequestTest(unittest.TestCase):
    def test_gemini(self) -> None:
        error = read_answer({"custom_id": "a", "status": "Error code 13: internal", "response": {}}, JOY)
        self.assertEqual((error.result, error.note), ("error", "Error code 13: internal"))
        blocked = read_answer({"custom_id": "a", "status": "", "response": {"promptFeedback": {"blockReason": "SAFETY"}}}, JOY)
        self.assertEqual((blocked.result, blocked.note), ("refused", "Reason given: SAFETY"))
        stopped = {"custom_id": "a", "response": {"candidates": [{"finishReason": "PROHIBITED_CONTENT"}]}}
        self.assertEqual(read_answer(stopped, JOY).result, "refused")
        self.assertEqual(read_answer({"custom_id": "a", "response": {}}, JOY).result, "empty")

    def test_qwen(self) -> None:
        for error, others_answered, result in (
            ("Output data may contain inappropriate content.", False, "refused"),
            ("Error code: 400 - {'code': 'data_inspection_failed'}", False, "refused"),
            ("Error code: 400", True, "refused"),  # no reason given, but nothing is wrong with the account
            ("Error code: 400", False, "error"),
            ("Error code: 400 - {'code': 'Arrearage'}", True, "error"),
            ("Connection error.", True, "error"),
        ):
            answer = read_failure({"custom_id": "a", "error": error}, others_answered)
            self.assertEqual(answer.result, result, error)
            self.assertIn(error, answer.note)
        self.assertEqual(read_failure({"custom_id": "a", "error": "Error code: 400"}, True).note, "Error code: 400, no reason given")


class GptTest(unittest.TestCase):
    """GPT's other cases. None has come back for real yet: these follow OpenAI's documentation (read 2026-12-20)."""

    def test_the_reasoning_is_kept_apart(self) -> None:
        line = gpt_line('{"joy": 7}', usage={"input_tokens": 100, "output_tokens": 90, "output_tokens_details": {"reasoning_tokens": 70}})
        line["response"]["body"]["output"].insert(0, {"type": "reasoning", "summary": [
            {"type": "summary_text", "text": "Fast."}, {"type": "summary_text", "text": "Loud."}]})
        line["response"]["body"]["output"].insert(1, {"type": "message", "phase": "commentary", "content": [
            {"type": "output_text", "text": "Listening now."}]})
        answer = read_answer(line, JOY)
        self.assertEqual((answer.result, answer.raw_answer, answer.reasoning), ("ok", '{"joy": 7}', "Fast.\nLoud."))
        self.assertEqual((answer.input_tokens, answer.output_tokens, answer.reasoning_tokens), (100, 20, 70))

    def test_the_same_labels_and_repairs_as_for_other_models(self) -> None:
        for text, result, repairs in (('```json\n[{"joy": 7}]\n```', "ok", "code_block+list"), ('{"sad": 1}', "incomplete", "none"),
                                      ("", "empty", "none"), ("I would say 7.", "unexpected", "none")):
            answer = read_answer(gpt_line(text), JOY)
            self.assertEqual((answer.result, answer.repairs), (result, repairs))
            self.assertNotIn("stopped because", answer.note)

    def test_cut_off(self) -> None:
        cut_off = read_answer(gpt_line('{"joy": ', "incomplete", incomplete_details={"reason": "max_output_tokens"}), JOY)
        self.assertEqual((cut_off.result, cut_off.note), ("cut_off", "Length limit reached (max_output_tokens)"))
        other = read_answer(gpt_line("", "incomplete", incomplete_details={"reason": "max_messages"}), JOY)
        self.assertEqual((other.result, other.note), ("empty", "no text; stopped because: max_messages"))

    def test_refused(self) -> None:
        refusal = gpt_line()
        refusal["response"]["body"]["output"][0]["content"] = [{"type": "refusal", "refusal": "I can't help with that."}]
        blocked = gpt_line("", "failed", output=[], error={"code": "bio_policy", "message": "Blocked."})
        for line, note in ((refusal, "Reason given: I can't help with that."), (blocked, "bio_policy: Blocked."),
                           (gpt_line('{"joy"', "incomplete", incomplete_details={"reason": "content_filter"}), "Reason given: content_filter")):
            answer = read_answer(line, JOY)
            self.assertEqual((answer.result, answer.note), ("refused", note))

    def test_lines_of_the_error_file(self) -> None:
        expired = {"custom_id": "a", "response": None, "error": {"code": "batch_expired", "message": "Too late."}}
        http = {"custom_id": "a", "error": None, "response": {"status_code": 400, "body": {
            "error": {"message": "Unsupported audio.", "type": "invalid_request_error", "code": None}}}}
        unclear = {"custom_id": "a", "error": {"code": "invalid_prompt", "message": "Invalid prompt."}, "response": None}
        for line, result, note in ((expired, "missing", "batch_expired: Too late."), (http, "error", "invalid_request_error: Unsupported audio."),
                                   (unclear, "error", "invalid_prompt: Invalid prompt."),
                                   (gpt_line("", "failed", error={"code": "server_error", "message": "Sorry."}), "error", "server_error: Sorry.")):
            answer = read_answer(line, JOY)
            self.assertEqual((answer.result, answer.note), (result, note))


class RulesPageTest(unittest.TestCase):
    def test_the_rules_page_defines_every_label_the_code_gives(self) -> None:
        page = (REPO / "docs/results-table.md").read_text(encoding="utf-8")
        table = page.split("## `result`")[1].split("\n## ")[0]
        defined = set(re.findall(r"^\| `(\w+)` \|", table, re.MULTILINE)) - {"result"}  # the heading
        code = (REPO / "answers.py").read_text(encoding="utf-8")
        given = set(re.findall(r'(?:return |Answer\()"(\w+)",', code))
        self.assertEqual(given | {"missing"}, defined)  # missing: given where the table is built


if __name__ == "__main__":
    unittest.main()
