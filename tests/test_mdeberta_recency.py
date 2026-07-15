from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdeberta_06_multimodal import serialize_text  # noqa: E402


class SerializeRecencyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = {
            "current_prompt": "fix it",
            "history": [
                {"role": "user", "content": "old request"},
                {
                    "role": "assistant_action",
                    "name": "read_file",
                    "args": {"path": "a.py"},
                    "result_summary": "read",
                },
            ],
            "session_meta": {
                "workspace": {"open_files": ["src/secret.py"]}
            },
        }

    def test_recency_markers_are_newest_first(self) -> None:
        value = serialize_text(
            self.sample, recent_events=6, history_recency_markers=True
        )
        newest = value.index("HISTORY_RECENCY=0")
        older = value.index("HISTORY_RECENCY=1")
        self.assertLess(newest, older)
        self.assertLess(newest, value.index("read_file"))

    def test_workspace_text_is_not_added(self) -> None:
        value = serialize_text(
            self.sample, recent_events=6, history_recency_markers=True
        )
        self.assertNotIn("src/secret.py", value)
        self.assertNotIn("[OPEN_FILES]", value)
        self.assertNotIn("[WORKSPACE]", value)

    def test_old_artifacts_keep_original_serialization(self) -> None:
        value = serialize_text(self.sample, recent_events=6)
        self.assertNotIn("HISTORY_RECENCY=", value)


if __name__ == "__main__":
    unittest.main()
