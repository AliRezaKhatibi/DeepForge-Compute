import unittest
from scripts.smoke import validate

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.e = dict(schema_version=1, device="cpu", seed=42, steps=30, gpu=None, initial_loss=5.0, final_loss=1.0)
    def test_valid(self):
        self.assertEqual(validate(self.e, "cpu"), self.e)
    def test_cpu_not_gpu(self):
        with self.assertRaises(ValueError):
            validate(self.e, "cuda")
    def test_nan(self):
        with self.assertRaises(ValueError):
            validate(dict(self.e, final_loss=float("nan")), "cpu")
    def test_increasing_loss(self):
        with self.assertRaises(ValueError):
            validate(dict(self.e, final_loss=6), "cpu")
    def test_wrong_seed(self):
        with self.assertRaises(ValueError):
            validate(dict(self.e, seed=43), "cpu")
    def test_missing_gpu(self):
        with self.assertRaises(ValueError):
            validate(dict(self.e, device="cuda"), "cuda")
