"""Tests that a slip in a prompt spec is refused, not turned into the wrong prompts (prompts.py)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from prompts import expand_prompt_instances, load_prompt_spec  # noqa: E402


class PromptSpecTest(unittest.TestCase):
    def prompts(self, kind: str, variables: str = "") -> list[str]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompt.yaml"
            path.write_text(f"prompt_id: p\nkind: {kind}\nprompt_text: 'Rate {{{{item}}}}'\n{variables}response_schema:\n  value: number\n")
            return [instance.prompt_text for instance in expand_prompt_instances(load_prompt_spec(path))]

    def test_a_list_of_values(self) -> None:
        self.assertEqual(self.prompts("templated", "variables:\n  item: [joy, fear]\n"), ["Rate joy", "Rate fear"])

    def test_slips_are_refused(self) -> None:
        for kind, variables, message in (
            ("templated", "variables:\n  item: joy\n", "item.*must be a list"),
            ("templated", "variables:\n  item: []\n", "item.*must be a list"),
            ("templated", "variables:\n  item: [joy, 3]\n", "item.*must be a list"),
            ("simple", "", "kind: templated"),
        ):
            with self.subTest(variables), self.assertRaisesRegex(ValueError, message):
                self.prompts(kind, variables)


if __name__ == "__main__":
    unittest.main()
