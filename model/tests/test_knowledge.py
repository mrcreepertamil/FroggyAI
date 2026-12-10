"""Tests for curated knowledge retrieval."""
import json
import tempfile
import unittest
from pathlib import Path

from knowledge import load_knowledge, retrieve_answer


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.entries = [{
            "title": "FroggyAI model",
            "keywords": ["FCT", "FroggyAI", "byte tokenizer", "transformer"],
            "answer": "FCT is the model used by FroggyAI.",
        }]

    def test_retrieves_matching_curated_answer(self):
        result = retrieve_answer("What model does FroggyAI use?", self.entries)
        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "FCT is the model used by FroggyAI.")

    def test_does_not_guess_on_unrelated_query(self):
        self.assertIsNone(retrieve_answer("How tall is Mount Everest?", self.entries))

    def test_empty_query_returns_no_match(self):
        self.assertIsNone(retrieve_answer("", self.entries))

    def test_loads_valid_json_entries(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "knowledge.json"
            path.write_text(json.dumps(self.entries), encoding="utf-8")
            self.assertEqual(load_knowledge(path), self.entries)

    def test_ignores_invalid_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "knowledge.json"
            path.write_text("{broken", encoding="utf-8")
            self.assertEqual(load_knowledge(path), [])


if __name__ == "__main__":
    unittest.main()
