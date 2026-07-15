import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

import local_qwen_teacher_17 as qwen17  # noqa: E402


class LocalQwenTeacher17Test(unittest.TestCase):
    def test_parse_exact_action(self) -> None:
        self.assertEqual(qwen17.parse_action("read_file"), "read_file")
        self.assertEqual(qwen17.parse_action("`run_tests`"), "run_tests")

    def test_parse_json_fallback(self) -> None:
        self.assertEqual(
            qwen17.parse_action('{"action":"grep_search"}'),
            "grep_search",
        )

    def test_parse_after_thinking_tag(self) -> None:
        self.assertEqual(
            qwen17.parse_action("reasoning text</think>\napply_patch"),
            "apply_patch",
        )

    def test_parse_rejects_ambiguous_output(self) -> None:
        self.assertIsNone(qwen17.parse_action("read_file or grep_search"))
        self.assertIsNone(qwen17.parse_action("unknown_action"))

    def test_prompt_requests_one_label(self) -> None:
        messages = qwen17.build_messages("CURRENT_USER_REQUEST: run tests")
        self.assertEqual(messages[-1]["role"], "user")
        self.assertTrue(messages[-1]["content"].endswith("NEXT_ACTION_LABEL="))
        self.assertIn("run_tests", messages[0]["content"])

    def test_checkpoint_fingerprint_changes_with_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}", encoding="utf-8")
            first = qwen17.checkpoint_fingerprint(root)
            (root / "model.safetensors").write_bytes(b"weights")
            second = qwen17.checkpoint_fingerprint(root)
            self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
