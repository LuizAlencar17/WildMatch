"""
Multimodal Fusion Pipelines for WildMatch.
Combines visual model predictions (BLIP or CLIP) with textual VLM descriptions and embeddings.
"""

from typing import Dict, Optional, List, Any
from .base import BasePipeline
from src.models.vlm import VisualDescriptionGenerator
from src.matchers.fusion import BLIPLLMFusionMatcher, CLIPLLMFusionMatcher


class WildMatchFusionPipeline(BasePipeline):
    """Unified pipeline for multimodal visual + LLM fusion species classification."""

    def __init__(
        self,
        vlm: str = "blip",
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        blip_model: str = "Salesforce/blip-itm-base-coco",
        clip_model: str = "ViT-L/14",
        alpha: Optional[float] = None,
        use_dynamic_alpha: bool = True,
        normalize_scores: bool = True,
        vlm_provider: str = "google",
        embedding_provider: str = "google",
        embedding_model: str = "gemini-embedding-001",
        **kwargs,
    ):
        """
        Initialize WildMatchFusionPipeline.

        Args:
            vlm: Visual foundation model ('blip' or 'clip')
            openai_api_key: OpenAI API key
            google_api_key: Google Gemini API key
            blip_model: BLIP model variant (if vlm='blip')
            clip_model: CLIP model variant (if vlm='clip')
            alpha: Static weight for visual score in [0.0, 1.0]
            use_dynamic_alpha: Calculate alpha dynamically via score distribution entropy
            normalize_scores: If True, normalize scores before fusion
            vlm_provider: Textual VLM provider ('google' or 'openai')
            embedding_provider: Text embedding provider ('google' or 'openai')
            embedding_model: Embedding model name
        """
        self.vlm_type = vlm.lower()
        self.vlm = VisualDescriptionGenerator(
            openai_api_key=openai_api_key,
            google_api_key=google_api_key,
        )

        embedding_provider = kwargs.pop("text_encoder_provider", embedding_provider)
        embedding_model = kwargs.pop("text_encoder_model", embedding_model)

        if self.vlm_type == "blip":
            self.matcher = BLIPLLMFusionMatcher(
                openai_api_key=openai_api_key,
                google_api_key=google_api_key,
                blip_model=blip_model,
                alpha=alpha,
                use_dynamic_alpha=use_dynamic_alpha,
                normalize_scores=normalize_scores,
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                **kwargs,
            )
        elif self.vlm_type == "clip":
            self.matcher = CLIPLLMFusionMatcher(
                openai_api_key=openai_api_key,
                google_api_key=google_api_key,
                clip_model=clip_model,
                alpha=alpha,
                use_dynamic_alpha=use_dynamic_alpha,
                normalize_scores=normalize_scores,
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                **kwargs,
            )
        else:
            raise ValueError(f"Unsupported VLM type '{vlm}'. Choose 'blip' or 'clip'.")

    def predict(
        self,
        image_path: str,
        knowledge_base: Dict[str, Dict],
        n_captions: int = 1,
        vlm_model: str = "gemini-3.5-flash-lite",
        descriptions: Optional[List[str]] = None,
        verbose: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Run multimodal fusion prediction.

        Args:
            image_path: Path to the image file
            knowledge_base: Knowledge base dictionary
            n_captions: Number of captions generated per image
            vlm_model: VLM model name for caption generation
            descriptions: Precomputed visual descriptions list (optional)
            verbose: If True, print verbose logs

        Returns:
            Dictionary with prediction, confidence, and fusion diagnostics
        """
        if descriptions is None:
            if verbose:
                print(f"Generating {n_captions} visual descriptions using {vlm_model}...")
            descriptions = self.vlm.generate_visual_description(
                image_path=image_path,
                model=vlm_model,
                num_samples=n_captions,
            )
        elif isinstance(descriptions, str):
            descriptions = [descriptions]

        result = self.matcher.predict_with_voting(
            image_path=image_path,
            image_descriptions=descriptions,
            knowledge_base=knowledge_base,
        )

        if verbose:
            print(f"  Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']:.2%}")
            if "alpha" in result and result["alpha"] is not None:
                print(f"  Visual Alpha: {result['alpha']:.3f}")

        result["captions"] = descriptions
        return result


class WildMatchBLIPLLMFusion(WildMatchFusionPipeline):
    """WildMatch pipeline fusing BLIP visual scores and LLM textual scores."""

    def __init__(self, **kwargs):
        super().__init__(vlm="blip", **kwargs)


class WildMatchCLIPLLMFusion(WildMatchFusionPipeline):
    """WildMatch pipeline fusing CLIP visual scores and LLM textual scores."""

    def __init__(self, **kwargs):
        super().__init__(vlm="clip", **kwargs)
