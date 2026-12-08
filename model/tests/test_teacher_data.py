"""Tests for parsing teacher-generated prompt/response drafts."""
import sys
import unittest

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from generate_teacher_data import extract_example


class TeacherDataTests(unittest.TestCase):
    def test_extracts_valid_json(self):
        item = extract_example('Here is data: {"prompt":"Hi","response":"Hello!"}')
        self.assertEqual(item, {"prompt": "Hi", "response": "Hello!"})

    def test_rejects_invalid_json(self):
        self.assertIsNone(extract_example('{"prompt": "Hi", "response": }'))

    def test_rejects_empty_fields(self):
        self.assertIsNone(extract_example('{"prompt":" ","response":"Hello"}'))

    def test_rejects_oversized_fields(self):
        self.assertIsNone(extract_example('{"prompt":"' + ("x" * 3001) + '","response":"ok"}'))


if __name__ == "__main__":
    unittest.main()
