"""
Base Matcher class for WildMatch species classification.
Provides shared normalization and result formatting utilities.
"""

from typing import Dict, List, Any
import numpy as np
from src.utils import normalize_score_dict


class BaseMatcher:
    """Base class for all WildMatch species matchers."""

    def __init__(self, normalize_scores: bool = True):
        """
        Initialize BaseMatcher.

        Args:
            normalize_scores: If True, normalize output scores to [0, 1] range
        """
        self.normalize_scores = normalize_scores

    def normalize_score_dict(self, scores: Dict[str, float]) -> Dict[str, float]:
        """
        Normalize score dictionary to [0, 1] range using min-max scaling.

        Args:
            scores: Dictionary of class name -> score

        Returns:
            Normalized scores dictionary
        """
        return normalize_score_dict(scores)

    def format_top_matches(
        self, scores: Dict[str, float], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Format top-k species predictions into sorted records.

        Args:
            scores: Dictionary of class name -> score
            top_k: Number of top results to return

        Returns:
            List of dicts with 'species' and 'score' keys
        """
        sorted_species = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            {"species": sp, "score": float(sc)} for sp, sc in sorted_species[:top_k]
        ]
