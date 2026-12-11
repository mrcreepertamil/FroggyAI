"""Tests for FCT's user-facing response quality guard."""
import unittest

from response_guard import fallback_response, is_readable_response, load_response_examples


class ResponseGuardTests(unittest.TestCase):
    def setUp(self):
        self.examples = load_response_examples("model/data/conversations.jsonl")

    def test_rejects_known_byte_level_gibberish(self):
        self.assertFalse(is_readable_response(
            "CTttamerotfun abanan koulanes modexonet rocodated pn tetapon"
        ))

    def test_rejects_the_recent_froggyai_gibberish_sample(self):
        self.assertFalse(is_readable_response(
            "A tin! te!harat inel wong n FT uthimoreadeero!llolen texanousde.. "
            "in oulefotorinrtanen tedets puteses Twutenibo tedmawas"
        ))

    def test_accepts_normal_sentence(self):
        self.assertTrue(is_readable_response("Hello! How can I help you today?"))

    def test_greeting_gets_a_natural_reply(self):
        self.assertEqual(
            fallback_response("Hi there!", self.examples),
            "Hi! What would you like to talk about?",
        )

    def test_known_question_retrieves_a_reviewed_answer(self):
        answer = fallback_response("What is a Transformer?", self.examples)
        self.assertIn("neural network architecture", answer)

    def test_unknown_question_does_not_return_gibberish(self):
        answer = fallback_response("Can you explain an obscure topic?", self.examples)
        self.assertTrue(is_readable_response(answer))
        self.assertEqual(answer, "I don't know that yet. Can we talk about something else?")


if __name__ == "__main__":
    unittest.main()
