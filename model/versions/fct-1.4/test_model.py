"""Smoke tests for the isolated FCT 1.4 architecture."""
import unittest
import torch
from model import FCT14, GroupedQueryAttention


class FCT14Tests(unittest.TestCase):
    def test_forward_and_backward(self):
        model = FCT14(vocab_size=64, block_size=16, dim=32, num_layers=2,
                      num_heads=4, num_kv_heads=2, hidden_dim=64, dropout=0.0)
        ids = torch.randint(0, 64, (2, 12))
        logits, loss = model(ids, ids)
        self.assertEqual(tuple(logits.shape), (2, 12, 64))
        self.assertIsNotNone(loss)
        loss.backward()
        self.assertIsNotNone(model.token_embedding.weight.grad)

    def test_gqa_output_shape(self):
        layer = GroupedQueryAttention(dim=32, num_heads=4, num_kv_heads=2, dropout=0.0)
        output = layer(torch.randn(2, 7, 32))
        self.assertEqual(tuple(output.shape), (2, 7, 32))

    def test_rejects_invalid_gqa(self):
        with self.assertRaises(ValueError):
            GroupedQueryAttention(dim=30, num_heads=4, num_kv_heads=2, dropout=0.0)


if __name__ == "__main__":
    unittest.main()
