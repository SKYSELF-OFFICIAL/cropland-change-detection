"""Offline checks for model identity, initial conditions and gate inputs."""
import unittest

import torch

from hticr import BASELINES, VARIANTS, build_model, verify_external


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.threads))
        torch.manual_seed(1)
        cls.pair = torch.rand(1, 6, 256, 256)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_registry(self):
        self.assertEqual(len(BASELINES), 7)
        self.assertEqual(len(VARIANTS), 7)
        with self.assertRaises(ValueError):
            build_model("unknown")
        with self.assertRaises(ValueError):
            build_model(size=384)
        with self.assertRaises(FileNotFoundError):
            verify_external("CD-Lamba", "tests/nonexistent")

    @torch.no_grad()
    def test_initial_middle_residual(self):
        torch.manual_seed(42)
        v3 = build_model("V3").eval()
        torch.manual_seed(42)
        v4 = build_model("V4").eval()
        stage = v4.stage2_refine
        self.assertEqual(stage.effective_beta().item(), 0)
        for key, tensor in v3.state_dict().items():
            self.assertTrue(torch.equal(tensor, v4.state_dict()[key]), key)
        torch.testing.assert_close(v3(self.pair), v4(self.pair), rtol=0, atol=0)
        for raw in (-0.4, 0.02, 1.0):
            stage.beta.fill_(raw)
            torch.testing.assert_close(stage.effective_beta(), 0.05 * torch.tanh(stage.beta / 0.05))

    @torch.no_grad()
    def test_deep_gate_intervention(self):
        torch.manual_seed(42)
        full = build_model("HTICR-Net").eval()
        torch.manual_seed(42)
        ablation = build_model("V5-no-Q").eval()
        self.assertEqual(sum(p.numel() for p in full.parameters()), 40897028)
        first, second = full.state_dict(), ablation.state_dict()
        self.assertEqual(first.keys(), second.keys())
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)
        for net in (full, ablation):
            net.return_aux = True
            captured = {}
            def capture(level):
                def record(module, inputs):
                    captured[level] = inputs[0].chunk(3, dim=1)[2].clone()
                return record
            handles = [getattr(net, "reliable" + level).gate_conv1.register_forward_pre_hook(
                       capture(level)) for level in ("3", "4")]
            try:
                logits, aux = net(self.pair)
            finally:
                for handle in handles:
                    handle.remove()
            self.assertEqual(tuple(logits.shape), (1, 1, 256, 256))
            self.assertTrue(torch.isfinite(logits).all())
            for level in ("3", "4"):
                q = aux["ed" + level]
                self.assertGreater(torch.count_nonzero(q).item(), 0)
                target = q if net is full else torch.zeros_like(q)
                self.assertTrue(torch.equal(captured[level], target))


if __name__ == "__main__":
    unittest.main()
