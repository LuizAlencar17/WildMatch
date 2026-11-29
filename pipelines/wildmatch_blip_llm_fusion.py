"""
WildMatch-BLIP-LLM-Fusion Pipeline.
Zero-shot fusion of BLIP visual scores and LLM textual scores.
Supports both Google Gemini and OpenAI models.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from typing import Dict, Optional
from src.vlm import VisualDescriptionGenerator
from src.matcher_blip_llm_fusion import BLIPLLMFusionMatcher


class WildMatchBLIPLLMFusion:
    """WildMatch pipeline with BLIP-LLM fusion matching."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        blip_model: str = "Salesforce/blip-vqa-base",
        alpha: Optional[float] = None,
        use_dynamic_alpha: bool = True,
        normalize_scores: bool = True,
        blip_prefix: str = "camera trap image of an animal. ",
        vlm_provider: str = "google",
        embedding_provider: str = "google",
        embedding_model: str = "gemini-embedding-001",
    ):
        """
        Initialize WildMatch-BLIP-LLM-Fusion pipeline.

        Args:
            openai_api_key: OpenAI API key (optional if using Google)
            google_api_key: Google Gemini API key (optional if using OpenAI)
            blip_model: BLIP model variant (default: "Salesforce/blip-vqa-base")
            alpha: Weight for visual score (if None or use_dynamic_alpha is True, uses entropy)
            use_dynamic_alpha: Whether to calculate alpha dynamically from score distribution entropy
            normalize_scores: If True, normalize scores before fusion
            blip_prefix: Prefix for BLIP text encoding from KB
            vlm_provider: VLM provider ('google' or 'openai')
            embedding_provider: Text embedding provider ('google' or 'openai')
            embedding_model: Text embedding model name
        """
        self.vlm_provider = vlm_provider
        self.vlm = VisualDescriptionGenerator(
            openai_api_key=openai_api_key,
            google_api_key=google_api_key,
        )
        self.matcher = BLIPLLMFusionMatcher(
            openai_api_key=openai_api_key,
            google_api_key=google_api_key,
            blip_model=blip_model,
            alpha=alpha,
            use_dynamic_alpha=use_dynamic_alpha,
            normalize_scores=normalize_scores,
            blip_prefix=blip_prefix,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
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
        Run WildMatch-BLIP-LLM-Fusion prediction.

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
            print(f"[WildMatch-BLIP-LLM-Fusion]")
            print(f"  Alpha (visual weight): {self.matcher.alpha}")
            print(f"  BLIP model: {self.matcher.blip.model_name}")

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

        # 2. Match using BLIP-LLM fusion
        if verbose:
            print(f"  Computing BLIP visual scores...")
            print(f"  Computing textual embedding scores ({self.matcher.embedding_provider})...")
            print(f"  Fusing scores...")

        if n_captions == 1:
            # Single prediction
            result = self.matcher.predict_species(
                image_path=image_path,
                image_description=descriptions[0],
                knowledge_base=knowledge_base,
            )
            # Add all_predictions for consistency
            result["all_predictions"] = [result["prediction"]]
            result["vote_counts"] = {result["prediction"]: 1}
        else:
            # Self-consistency with voting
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
