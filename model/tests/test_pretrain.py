"""Tests for FCT self-supervised text pretraining data preparation."""
import unittest

from pretrain import split_corpus


class FCTPretrainingTests(unittest.TestCase):
    def test_corpus_is_split_into_separate_train_validation_and_test_regions(self):
        data = bytes(range(100))
        train, validation, test = split_corpus(data, 0.1, 0.1, 8)
        self.assertEqual(train + validation + test, data)
        self.assertGreater(len(train), 8)
        self.assertGreater(len(validation), 8)
        self.assertGreater(len(test), 8)
        self.assertFalse(set(train) & set(validation))

    def test_too_small_corpus_is_rejected(self):
        with self.assertRaises(SystemExit):
            split_corpus(b"tiny", 0.1, 0.1, 8)


if __name__ == "__main__":
    unittest.main()
