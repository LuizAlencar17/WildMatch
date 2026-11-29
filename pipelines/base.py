"""
Base pipeline class for WildMatch species classification.
"""

from typing import Dict, Any


class BasePipeline:
    """Base class for WildMatch prediction pipelines."""

    def predict(
        self,
        image_path: str,
        knowledge_base: Dict[str, Dict],
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Run species prediction for an image against a knowledge base.

        Args:
            image_path: Path to the input image file
            knowledge_base: Species profiles dictionary

        Returns:
            Dictionary containing prediction, confidence, scores, and diagnostics
        """
        raise NotImplementedError("Subclasses must implement predict().")
