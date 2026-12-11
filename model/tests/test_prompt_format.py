"""Tests for shared FCT training/inference prompt formatting."""
import unittest
from types import SimpleNamespace

from prompt_format import build_inference_prompt, format_history_prompt


class PromptFormatTests(unittest.TestCase):
    def test_training_history_uses_real_newlines(self):
        prompt = format_history_prompt([
            ("user", "My project is FroggyAI."),
            ("assistant", "Got it."),
            ("user", "What is it called?"),
        ])
        self.assertEqual(
            prompt,
            "User: My project is FroggyAI.\nFCT: Got it.\nUser: What is it called?\nFCT:",
        )
        self.assertNotIn("\\n", prompt)

    def test_inference_includes_recent_conversation_turns(self):
        messages = [
            SimpleNamespace(role="user", content="My project is FroggyAI."),
            SimpleNamespace(role="assistant", content="Got it."),
            SimpleNamespace(role="user", content="What is my project called?"),
        ]
        prompt = build_inference_prompt(messages, block_size=512).decode("utf-8")
        self.assertIn("User: My project is FroggyAI.", prompt)
        self.assertIn("FCT: Got it.", prompt)
        self.assertTrue(prompt.endswith("FCT:"))
        self.assertEqual(prompt.count("FCT:"), 2)  # one prior assistant label, one generation marker

    def test_inference_prompt_respects_byte_context_limit(self):
        messages = [
            SimpleNamespace(role="user", content="Earlier context " * 100),
            SimpleNamespace(role="assistant", content="Earlier answer " * 100),
            SimpleNamespace(role="user", content="Latest question?"),
        ]
        prompt = build_inference_prompt(messages, block_size=128)
        self.assertLessEqual(len(prompt), 127)
        self.assertTrue(prompt.endswith(b"FCT:"))
        self.assertEqual(prompt.count(b"FCT:"), 1)

    def test_system_message_is_bounded(self):
        messages = [
            SimpleNamespace(role="system", content="instruction " * 100),
            SimpleNamespace(role="user", content="Hi"),
        ]
        prompt = build_inference_prompt(messages, block_size=128)
        self.assertLessEqual(len(prompt), 127)
        self.assertIn(b"User: Hi", prompt)


if __name__ == "__main__":
    unittest.main()
