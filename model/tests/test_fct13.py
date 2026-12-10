"""Regression tests for the optional FCT 1.3 sparse-MoE path."""
import unittest

import torch

from froggy_model import (
    FCT, FCT_ARCHITECTURE, FCT13_ARCHITECTURE, FCT13_VERSION,
    model_from_checkpoint,
)


class FCT13Tests(unittest.TestCase):
    def small_config(self, **overrides):
        config = {"vocab_size": 256, "block_size": 16, "n_embd": 16,
                  "n_head": 2, "n_layer": 1, "dropout": 0.0}
        config.update(overrides)
        return config

    def test_sparse_moe_forward_and_loss_are_finite(self):
        model = FCT(**self.small_config(num_experts=4))
        tokens = torch.randint(0, 256, (2, 8))
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, 256))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_sparse_moe_backpropagates_to_router_and_experts(self):
        model = FCT(**self.small_config(num_experts=3))
        tokens = torch.randint(0, 256, (2, 8))
        _, loss = model(tokens, tokens)
        loss.backward()
        self.assertIsNotNone(model.moe.router.weight.grad)
        self.assertTrue(torch.isfinite(model.moe.router.weight.grad).all().item())
        self.assertTrue(any(p.grad is not None for p in model.moe.experts.parameters()))

    def test_top_k_moe_routes_to_multiple_experts_and_uses_swiglu(self):
        model = FCT(**self.small_config(num_experts=4, moe_top_k=2, final_norm="rmsnorm"))
        tokens = torch.randint(0, 256, (2, 8))
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, 256))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(model.moe.top_k, 2)
        self.assertEqual(model.final_norm.__class__.__name__, "RMSNorm")
        self.assertEqual(model.moe.experts[0].__class__.__name__, "SwiGLUExpert")

    def test_invalid_moe_top_k_is_rejected(self):
        with self.assertRaises(ValueError):
            FCT(**self.small_config(num_experts=3, moe_top_k=4))

    def test_fct20_has_no_moe_parameters(self):
        model = FCT(**self.small_config())
        self.assertIsNone(model.moe)
        logits, _ = model(torch.randint(0, 256, (1, 5)))
        self.assertEqual(tuple(logits.shape), (1, 5, 256))

    def test_checkpoint_loader_accepts_fct13_architecture(self):
        config = self.small_config(num_experts=4, moe_top_k=2, final_norm="rmsnorm")
        model = FCT(**config)
        checkpoint = {"architecture": FCT13_ARCHITECTURE,
                      "model_config": config, "model_version": FCT13_VERSION}
        restored = model_from_checkpoint(checkpoint)
        restored.load_state_dict(model.state_dict())
        self.assertEqual(restored.moe.num_experts, 4)

    def test_checkpoint_loader_keeps_fct20_architecture(self):
        config = self.small_config()
        restored = model_from_checkpoint({
            "architecture": FCT_ARCHITECTURE, "model_config": config,
        })
        self.assertIsNone(restored.moe)


if __name__ == "__main__":
    unittest.main()
