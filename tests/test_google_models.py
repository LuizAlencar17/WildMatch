"""
Unit tests for Google Gemini and GenAI models integration in WildMatch.
Verifies VLM generation, LLM matching, and embedding interfaces.
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from src.vlm import VisualDescriptionGenerator
from src.matcher import SpeciesMatcher
from src.matcher_blip_llm_fusion import BLIPLLMFusionMatcher
from src.matcher_clip_llm_fusion import CLIPLLMFusionMatcher


class TestGoogleModelsIntegration(unittest.TestCase):
    """Test suite for Google GenAI model interfaces."""

    @classmethod
    def setUpClass(cls):
        if load_dotenv is not None:
            load_dotenv()
        cls.google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

    def test_vlm_initialization(self):
        """VisualDescriptionGenerator initializes Google client when key is available."""
        vlm = VisualDescriptionGenerator()
        if self.google_key:
            self.assertIsNotNone(vlm.google_client)
            self.assertEqual(vlm.google_api_key, self.google_key)

    def test_matcher_initialization(self):
        """SpeciesMatcher initializes Google client when key is available."""
        matcher = SpeciesMatcher()
        if self.google_key:
            self.assertIsNotNone(matcher.google_client)

    def test_blip_fusion_google_embedding(self):
        """BLIPLLMFusionMatcher creates Google embeddings correctly."""
        if not self.google_key:
            self.skipTest("Google API key not found in environment.")

        # Test with mock/dummy blip model or minimal init
        matcher = BLIPLLMFusionMatcher(
            embedding_provider="google",
            embedding_model="gemini-embedding-001",
        )
        emb = matcher.get_text_embedding("A photo of an African elephant in the wild.")
        self.assertIsInstance(emb, np.ndarray)
        self.assertEqual(emb.shape[0], 3072)
        self.assertAlmostEqual(np.linalg.norm(emb), 1.0, places=4)

    def test_clip_fusion_google_embedding(self):
        """CLIPLLMFusionMatcher creates Google embeddings correctly."""
        if not self.google_key:
            self.skipTest("Google API key not found in environment.")

        matcher = CLIPLLMFusionMatcher(
            clip_model="ViT-B/32",  # Smaller model for quick test
            text_encoder_provider="google",
            text_encoder_model="gemini-embedding-001",
        )
        emb = matcher.get_text_embedding("A photo of a zebra grazing in Serengeti.")
        self.assertIsInstance(emb, np.ndarray)
        self.assertEqual(emb.shape[0], 3072)
        self.assertAlmostEqual(np.linalg.norm(emb), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
