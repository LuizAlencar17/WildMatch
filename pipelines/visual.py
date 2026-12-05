"""
Pure Visual Pipelines for WildMatch (BLIP and CLIP zero-shot baselines).
"""

from typing import Dict, Optional, Any
from .base import BasePipeline
from src.matchers.visual import BLIPMatcher, CLIPMatcher


class WildMatchVisualPipeline(BasePipeline):
    """Unified pipeline for pure visual zero-shot species classification."""

    def __init__(
        self,
        vlm: str = "blip",
        blip_model: str = "Salesforce/blip-itm-base-coco",
        clip_model: str = "ViT-L/14",
        normalize_scores: bool = True,
        prefix: Optional[str] = None,
        **kwargs,
    ):
        self.vlm_type = vlm.lower()
        if self.vlm_type == "blip":
            blip_prefix = prefix or "camera trap image of an animal. "
            self.matcher = BLIPMatcher(
                blip_model=blip_model,
                normalize_scores=normalize_scores,
                blip_prefix=blip_prefix,
                **kwargs,
            )
        elif self.vlm_type == "clip":
            clip_prefix = prefix or "camera trap image of an animal. "
            self.matcher = CLIPMatcher(
                clip_model=clip_model,
                normalize_scores=normalize_scores,
                clip_prefix=clip_prefix,
                **kwargs,
            )
        else:
            raise ValueError(f"Unsupported visual model '{vlm}'. Choose 'blip' or 'clip'.")

    def predict(
        self,
        image_path: str,
        knowledge_base: Dict[str, Dict],
        verbose: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Run zero-shot visual prediction."""
        result = self.matcher.match(image_path, knowledge_base)
        if verbose:
            print(f"  [{self.vlm_type.upper()}] Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']:.2%}")
        return result


class WildMatchBLIP(WildMatchVisualPipeline):
    """WildMatch pipeline with pure BLIP visual-text matching."""

    def __init__(
        self,
        blip_model: str = "Salesforce/blip-itm-base-coco",
        normalize_scores: bool = True,
        blip_prefix: str = "camera trap image of an animal. ",
        **kwargs,
    ):
        super().__init__(
            vlm="blip",
            blip_model=blip_model,
            normalize_scores=normalize_scores,
            prefix=blip_prefix,
            **kwargs,
        )


class WildMatchCLIP(WildMatchVisualPipeline):
    """WildMatch pipeline with pure CLIP visual matching."""

    def __init__(
        self,
        clip_model: str = "ViT-L/14",
        normalize_scores: bool = True,
        clip_prefix: str = "camera trap image of an animal. ",
        **kwargs,
    ):
        super().__init__(
            vlm="clip",
            clip_model=clip_model,
            normalize_scores=normalize_scores,
            prefix=clip_prefix,
            **kwargs,
        )
