"""
Unit and integration tests for dynamic entropy-based multimodal score fusion.
Verifies theoretical properties, edge cases, numerical stability, and matcher integration.
"""

import os
import sys
import math
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import compute_distribution_entropy, compute_dynamic_alpha


class TestEntropyFusion(unittest.TestCase):
    """Test suite for entropy calculation and dynamic alpha fusion."""

    def test_peaked_distribution_has_near_zero_entropy(self):
        """A peaked distribution (one dominant class) should have near 0 entropy and certainty close to 1."""
        scores = {"zebra": 100.0, "lion": 0.0, "giraffe": 0.0, "elephant": 0.0}
        h, h_norm, c = compute_distribution_entropy(scores)
        self.assertAlmostEqual(h, 0.0, places=3)
        self.assertAlmostEqual(h_norm, 0.0, places=3)
        self.assertAlmostEqual(c, 1.0, places=3)

    def test_uniform_distribution_has_maximum_entropy(self):
        """A uniform distribution should have maximum entropy ln(K) and certainty 0."""
        scores = {"zebra": 1.0, "lion": 1.0, "giraffe": 1.0, "elephant": 1.0}
        h, h_norm, c = compute_distribution_entropy(scores)
        k = len(scores)
        self.assertAlmostEqual(h, math.log(k), places=3)
        self.assertAlmostEqual(h_norm, 1.0, places=3)
        self.assertAlmostEqual(c, 0.0, places=3)

    def test_visual_lower_entropy_favors_visual(self):
        """When visual score has lower entropy than textual, alpha must be > 0.5 (favoring visual)."""
        visual_scores = {"zebra": 5.0, "lion": 0.1, "giraffe": 0.1, "elephant": 0.1}  # High confidence
        textual_scores = {"zebra": 1.1, "lion": 1.0, "giraffe": 1.0, "elephant": 0.9}  # Ambiguous / flat
        alpha, diag = compute_dynamic_alpha(visual_scores, textual_scores)

        self.assertLess(diag["h_visual"], diag["h_textual"])
        self.assertGreater(diag["certainty_visual"], diag["certainty_textual"])
        self.assertGreater(alpha, 0.5)
        print(f"\n[Test Visual Favored] Hv: {diag['h_visual']:.4f} < Ht: {diag['h_textual']:.4f} => Alpha: {alpha:.4f} (> 0.5)")

    def test_textual_lower_entropy_favors_textual(self):
        """When textual score has lower entropy than visual, alpha must be < 0.5 (favoring textual)."""
        visual_scores = {"zebra": 1.1, "lion": 1.0, "giraffe": 1.0, "elephant": 0.9}  # Ambiguous / flat
        textual_scores = {"zebra": 5.0, "lion": 0.1, "giraffe": 0.1, "elephant": 0.1}  # High confidence
        alpha, diag = compute_dynamic_alpha(visual_scores, textual_scores)

        self.assertLess(diag["h_textual"], diag["h_visual"])
        self.assertGreater(diag["certainty_textual"], diag["certainty_visual"])
        self.assertLess(alpha, 0.5)
        print(f"[Test Textual Favored] Ht: {diag['h_textual']:.4f} < Hv: {diag['h_visual']:.4f} => Alpha: {alpha:.4f} (< 0.5)")

    def test_equivalent_entropy_yields_balanced_weights(self):
        """When both modalities have equivalent entropy, alpha must be exactly 0.5."""
        visual_scores = {"zebra": 3.0, "lion": 1.5, "giraffe": 0.5, "elephant": 0.1}
        textual_scores = {"zebra": 3.0, "lion": 1.5, "giraffe": 0.5, "elephant": 0.1}
        alpha, diag = compute_dynamic_alpha(visual_scores, textual_scores)

        self.assertAlmostEqual(diag["h_visual"], diag["h_textual"], places=5)
        self.assertAlmostEqual(alpha, 0.5, places=5)
        print(f"[Test Equal Entropy] Hv: {diag['h_visual']:.4f} == Ht: {diag['h_textual']:.4f} => Alpha: {alpha:.4f} (== 0.5)")

    def test_both_uniform_distributions_balanced(self):
        """When both modalities are completely uniform (zero certainty), alpha must default to 0.5."""
        visual_scores = {"zebra": 2.0, "lion": 2.0, "giraffe": 2.0, "elephant": 2.0}
        textual_scores = {"zebra": 0.5, "lion": 0.5, "giraffe": 0.5, "elephant": 0.5}
        alpha, diag = compute_dynamic_alpha(visual_scores, textual_scores)

        self.assertAlmostEqual(diag["certainty_visual"], 0.0, places=5)
        self.assertAlmostEqual(diag["certainty_textual"], 0.0, places=5)
        self.assertAlmostEqual(alpha, 0.5, places=5)
        print(f"[Test Both Uniform] Cv: 0, Ct: 0 => Alpha: {alpha:.4f} (== 0.5)")

    def test_numerical_stability_edge_cases(self):
        """Tests extreme values, underflow/overflow prevention, negative scores, and single class."""
        # Extreme large values (overflow test)
        v_large = {"a": 1e9, "b": 1e9 - 100}
        t_large = {"a": 10.0, "b": 10.0}
        alpha_large, _ = compute_dynamic_alpha(v_large, t_large)
        self.assertFalse(math.isnan(alpha_large))
        self.assertGreaterEqual(alpha_large, 0.0)
        self.assertLessEqual(alpha_large, 1.0)

        # Extreme small negative values
        v_neg = {"a": -1000.0, "b": -1005.0}
        t_neg = {"a": -50.0, "b": -50.0}
        alpha_neg, _ = compute_dynamic_alpha(v_neg, t_neg)
        self.assertFalse(math.isnan(alpha_neg))

        # Empty or single class
        h_single, _, c_single = compute_distribution_entropy({"a": 1.0})
        self.assertEqual(h_single, 0.0)
        self.assertEqual(c_single, 1.0)

    def test_fuse_scores_integration(self):
        """Test fuse_scores weighting behavior directly."""
        from src.matcher_clip_llm_fusion import CLIPLLMFusionMatcher

        # Mock-like matcher without loading heavy transformer models
        class DummyMatcher(CLIPLLMFusionMatcher):
            def __init__(self, alpha=None, use_dynamic_alpha=True, normalize_scores=True):
                self.alpha = alpha
                self.use_dynamic_alpha = use_dynamic_alpha
                self.normalize_scores = normalize_scores
                self.last_alpha = alpha
                self.last_diagnostics = {}

        matcher_dyn = DummyMatcher(alpha=None, use_dynamic_alpha=True)

        # 1. Peaked visual, flat textual -> fused should be dominated by visual
        v_scores = {"zebra": 1.0, "lion": 0.0, "giraffe": 0.0, "elephant": 0.0}
        t_scores = {"zebra": 0.25, "lion": 0.25, "giraffe": 0.25, "elephant": 0.25}

        fused = matcher_dyn.fuse_scores(v_scores, t_scores)
        self.assertGreater(matcher_dyn.last_alpha, 0.9)
        self.assertAlmostEqual(fused["zebra"], 1.0, places=2)
        print(f"[Matcher Integration] Dynamic Alpha (Visual Peaked): {matcher_dyn.last_alpha:.4f}")

        # 2. Peaked textual, flat visual -> fused should be dominated by textual
        v_scores2 = {"zebra": 0.25, "lion": 0.25, "giraffe": 0.25, "elephant": 0.25}
        t_scores2 = {"zebra": 0.0, "lion": 1.0, "giraffe": 0.0, "elephant": 0.0}

        fused2 = matcher_dyn.fuse_scores(v_scores2, t_scores2)
        self.assertLess(matcher_dyn.last_alpha, 0.1)
        self.assertAlmostEqual(fused2["lion"], 1.0, places=2)
        print(f"[Matcher Integration] Dynamic Alpha (Textual Peaked): {matcher_dyn.last_alpha:.4f}")

        # 3. Static override
        matcher_static = DummyMatcher(alpha=0.7, use_dynamic_alpha=False)
        fused_static = matcher_static.fuse_scores(v_scores, t_scores)
        self.assertEqual(matcher_static.last_alpha, 0.7)
        print(f"[Matcher Integration] Static Alpha Override: {matcher_static.last_alpha}")


if __name__ == "__main__":
    unittest.main()
