"""Tests for FCT's optional multi-token prediction objective."""
import unittest
import torch
from froggy_model import FCT


class FCTMTPTests(unittest.TestCase):
    def test_mtp_heads_add_training_loss_and_backpropagate(self):
        model = FCT(vocab_size=256, block_size=16, n_embd=16, n_head=2,
                    n_layer=1, dropout=0.0, mtp_depth=2, mtp_loss_weight=0.2)
        tokens = torch.randint(0, 256, (2, 8))
        targets = torch.roll(tokens, shifts=-1, dims=1)
        _, loss = model(tokens, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.future_prediction_heads[0].weight.grad)
        self.assertIsNotNone(model.future_prediction_heads[1].weight.grad)

    def test_mtp_disabled_has_no_auxiliary_heads(self):
        model = FCT(vocab_size=256, block_size=16, n_embd=16, n_head=2,
                    n_layer=1, dropout=0.0, mtp_depth=0)
        self.assertEqual(len(model.future_prediction_heads), 0)

    def test_generation_still_uses_main_prediction_head(self):
        model = FCT(vocab_size=256, block_size=16, n_embd=16, n_head=2,
                    n_layer=1, dropout=0.0, mtp_depth=2)
        result = model.generate(torch.tensor([[65, 66]]), max_new_tokens=2)
        self.assertEqual(result.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
