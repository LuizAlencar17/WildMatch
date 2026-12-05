"""
Unit tests for BLIP candidate answers generation, prior calibration, and matcher.
"""

import os
import sys
import unittest
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.blip import build_candidate_answers, SPECIES_SYNONYMS


class TestBLIPMatcher(unittest.TestCase):
    """Test suite for BLIP species synonyms and VQA candidate answer generation."""

    def test_build_candidate_answers_with_synonyms_and_wikipedia_title(self):
        """Knowledge base with compound keys and wikipedia titles should be expanded into natural English."""
        mock_kb = {
            "hyenaspotted": {
                "description": "The spotted hyena has a robust body and distinctive spots.",
                "wikipedia_title": "Spotted hyena",
            },
            "hippopotamus": {
                "description": "Large semi-aquatic mammal.",
                "wikipedia_title": "Hippopotamus",
            },
            "equus quagga": {
                "description": "Plains zebra native to Africa.",
                "wikipedia_title": "Plains zebra",
            },
            "zebra": {
                "description": "African equines with black and white stripes.",
                "wikipedia_title": "Zebra",
            },
        }

        candidate_answers = build_candidate_answers(mock_kb)

        self.assertIn("hyenaspotted", candidate_answers)
        self.assertIn("hyena", candidate_answers["hyenaspotted"])
        self.assertIn("spotted hyena", candidate_answers["hyenaspotted"])

        self.assertIn("hippopotamus", candidate_answers)
        self.assertIn("hippo", candidate_answers["hippopotamus"])

        self.assertIn("equus quagga", candidate_answers)
        self.assertIn("zebra", candidate_answers["equus quagga"])
        self.assertIn("plains zebra", candidate_answers["equus quagga"])

    def test_candidate_answers_are_deduplicated_and_clean(self):
        """Duplicate candidate strings should be removed while preserving order."""
        mock_kb = {
            "zebra": {
                "description": "Zebras have stripes. Also known as zebra.",
                "wikipedia_title": "Zebra",
            }
        }
        candidate_answers = build_candidate_answers(mock_kb)
        zebra_answers = candidate_answers["zebra"]
        self.assertEqual(len(zebra_answers), len(set(zebra_answers)))
        self.assertEqual(zebra_answers[0], "zebra")


if __name__ == "__main__":
    unittest.main()
