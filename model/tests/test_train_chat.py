"""Tests for FCT conversational training configuration and data preparation."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from train_chat import load_examples, resolve_model_config
from froggy_model import FCT_TOKENIZER, FCT_ARCHITECTURE, FCT13_ARCHITECTURE, LEGACY_ARCHITECTURE


def make_args(**overrides):
    values = {
        "block_size": None,
        "n_embd": None,
        "n_head": None,
        "n_layer": None,
        "dropout": None,
        "architecture": None,
        "num_experts": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FCTChatTrainingTests(unittest.TestCase):
    def test_scratch_config_uses_documented_defaults(self):
        config = resolve_model_config(make_args(), None)
        self.assertEqual(config["block_size"], 512)
        self.assertEqual(config["n_embd"], 128)
        self.assertEqual(config["n_head"], 4)
        self.assertEqual(config["n_layer"], 4)
        self.assertEqual(config["vocab_size"], 256)

    def test_checkpoint_config_is_preserved_for_fine_tuning(self):
        saved = {
            "vocab_size": 256,
            "block_size": 64,
            "n_embd": 32,
            "n_head": 2,
            "n_layer": 1,
            "dropout": 0.05,
        }
        config = resolve_model_config(
            make_args(), {"model_config": saved, "tokenizer": FCT_TOKENIZER, "architecture": LEGACY_ARCHITECTURE}
        )
        self.assertEqual(config, saved)

    def test_incompatible_architecture_override_is_rejected(self):
        saved = {
            "vocab_size": 256,
            "block_size": 64,
            "n_embd": 32,
            "n_head": 2,
            "n_layer": 1,
            "dropout": 0.1,
        }
        with self.assertRaises(SystemExit):
            resolve_model_config(
                make_args(block_size=128),
                {"model_config": saved, "tokenizer": FCT_TOKENIZER},
            )

    def test_incompatible_tokenizer_is_rejected(self):
        saved = {
            "vocab_size": 256,
            "block_size": 64,
            "n_embd": 32,
            "n_head": 2,
            "n_layer": 1,
            "dropout": 0.1,
        }
        with self.assertRaises(SystemExit):
            resolve_model_config(
                make_args(),
                {"model_config": saved, "tokenizer": "some-other-tokenizer"},
            )

    def test_v2_checkpoint_architecture_is_accepted(self):
        saved = {
            "vocab_size": 256, "block_size": 512, "n_embd": 128,
            "n_head": 4, "n_layer": 4, "dropout": 0.1,
        }
        config = resolve_model_config(
            make_args(), {"model_config": saved, "tokenizer": FCT_TOKENIZER,
                          "architecture": FCT_ARCHITECTURE}
        )
        self.assertEqual(config["block_size"], 512)

    def test_fct13_scratch_config_enables_sparse_experts(self):
        config = resolve_model_config(
            make_args(architecture="fct-1.3-moe"), None
        )
        self.assertEqual(config["num_experts"], 4)
        self.assertEqual(config["moe_aux_loss_weight"], 0.01)

    def test_fct13_checkpoint_architecture_is_accepted(self):
        saved = {
            "vocab_size": 256, "block_size": 512, "n_embd": 128,
            "n_head": 4, "n_layer": 4, "dropout": 0.1,
            "num_experts": 4, "moe_aux_loss_weight": 0.01,
        }
        config = resolve_model_config(
            make_args(), {
                "model_config": saved, "tokenizer": FCT_TOKENIZER,
                "architecture": FCT13_ARCHITECTURE,
            }
        )
        self.assertEqual(config["num_experts"], 4)

    def test_fct13_cannot_be_switched_during_checkpoint_finetuning(self):
        saved = {
            "vocab_size": 256, "block_size": 512, "n_embd": 128,
            "n_head": 4, "n_layer": 4, "dropout": 0.1,
        }
        with self.assertRaises(SystemExit):
            resolve_model_config(
                make_args(architecture="fct-1.3-moe"),
                {"model_config": saved, "tokenizer": FCT_TOKENIZER,
                 "architecture": FCT_ARCHITECTURE},
            )

    def test_jsonl_examples_only_train_on_response_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "examples.jsonl"
            path.write_text(
                json.dumps({"prompt": "User: Hi\nFCT:", "response": "Hello!"})
                + "\n"
                + json.dumps({"prompt": "User: Bye\nFCT:", "response": "Goodbye!"})
                + "\n",
                encoding="utf-8",
            )
            examples = load_examples(path, block_size=32)
        self.assertEqual(len(examples), 2)
        x, y = examples[0]
        self.assertEqual(tuple(x.shape), (32,))
        self.assertEqual(tuple(y.shape), (32,))
        self.assertTrue((y == -100).any().item())
        self.assertTrue((y != -100).any().item())


if __name__ == "__main__":
    unittest.main()
