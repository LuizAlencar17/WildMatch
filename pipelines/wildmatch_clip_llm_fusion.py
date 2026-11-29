"""
WildMatch-CLIP-LLM-Fusion Pipeline.
Zero-shot fusion of CLIP visual scores and LLM textual scores.
Supports both Google Gemini and OpenAI models.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from typing import Dict, Optional
from src.vlm import VisualDescriptionGenerator
from src.matcher_clip_llm_fusion import CLIPLLMFusionMatcher


class WildMatchCLIPLLMFusion:
    """WildMatch pipeline with CLIP-LLM fusion matching."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        clip_model: str = "ViT-L/14",
        alpha: Optional[float] = None,
        use_dynamic_alpha: bool = True,
        normalize_scores: bool = True,
        clip_prefix: str = "camera trap image of an animal. ",
        vlm_provider: str = "google",
        text_encoder_provider: str = "google",
        text_encoder_model: str = "gemini-embedding-001",
    ):
        """
        Initialize WildMatch-CLIP-LLM-Fusion pipeline.

        Args:
            openai_api_key: OpenAI API key (optional if using Google)
            google_api_key: Google Gemini API key (optional if using OpenAI)
            clip_model: CLIP model variant
            alpha: Weight for visual score (if None or use_dynamic_alpha is True, uses entropy)
            use_dynamic_alpha: Whether to calculate alpha dynamically from score distribution entropy
            normalize_scores: If True, normalize scores before fusion
            clip_prefix: Prefix for CLIP text encoding from KB
            vlm_provider: VLM provider ('google' or 'openai')
            text_encoder_provider: Text embedding provider ('google', 'modernbert', 'openai')
            text_encoder_model: Text embedding model name
        """
        self.vlm_provider = vlm_provider
        self.vlm = VisualDescriptionGenerator(
            openai_api_key=openai_api_key,
            google_api_key=google_api_key,
        )
        self.matcher = CLIPLLMFusionMatcher(
            openai_api_key=openai_api_key,
            google_api_key=google_api_key,
            clip_model=clip_model,
            alpha=alpha,
            use_dynamic_alpha=use_dynamic_alpha,
            normalize_scores=normalize_scores,
            clip_prefix=clip_prefix,
            text_encoder_provider=text_encoder_provider,
            text_encoder_model=text_encoder_model,
        )

    def predict(
        self,
        image_path: str,
        knowledge_base: Dict[str, Dict],
        n_captions: int = 1,
        vlm_model: str = "gemini-3.5-flash",
        descriptions: Optional[list] = None,
        verbose: bool = False,
    ) -> Dict:
        """
        Run WildMatch-CLIP-LLM-Fusion prediction.

        Args:
            image_path: Path to image
            knowledge_base: Knowledge base dictionary
            n_captions: Number of captions for self-consistency
            vlm_model: VLM model for description generation
            descriptions: Pre-generated captions (optional, avoids re-generation)
            verbose: If True, print progress

        Returns:
            Prediction result dictionary
        """
        if verbose:
            print(f"[WildMatch-CLIP-LLM-Fusion]")
            print(f"  Alpha (visual weight): {self.matcher.alpha}")
            print(f"  CLIP model: {self.matcher.clip.model_name}")

        # 1. Generate or use existing image descriptions
        if descriptions is None:
            if verbose:
                print(f"  Generating {n_captions} caption(s) using {self.vlm_provider}/{vlm_model}...")
            descriptions = self.vlm.generate_visual_description(
                image_path,
                model=vlm_model,
                num_samples=n_captions,
                provider=self.vlm_provider,
            )

        if not descriptions or len(descriptions) == 0:
            return {
                "prediction": None,
                "confidence": 0.0,
                "error": "Failed to generate visual descriptions",
            }

        if verbose and n_captions > 1:
            for i, desc in enumerate(descriptions, 1):
                if desc:
                    print(f"    Caption {i}: {desc[:100]}...")

        # 2. Match using CLIP-LLM fusion
        if verbose:
            print(f"  Computing CLIP visual scores...")
            print(f"  Computing textual embedding scores ({self.matcher.text_encoder_provider})...")
            print(f"  Fusing scores...")

        result = self.matcher.predict_with_voting(
            image_path=image_path,
            image_descriptions=descriptions,
            knowledge_base=knowledge_base,
        )

        result["captions"] = descriptions

        if verbose:
            print(f"\n  ✓ Prediction: {result['prediction']}")
            print(f"    Confidence: {result['confidence']:.2%}")
            if "final_score" in result:
                print(f"    Final score: {result['final_score']:.3f}")
            if "top_matches" in result:
                print(f"    Top 3: {result['top_matches'][:3]}")

        return result

    def clear_cache(self):
        """Clear matcher's embedding caches."""
        self.matcher.clear_cache()
