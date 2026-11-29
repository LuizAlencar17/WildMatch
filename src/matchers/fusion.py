"""
Multimodal Fusion Matchers for WildMatch.
Provides unified dynamic entropy-based fusion combining visual model scores (BLIP/CLIP)
with text embedding similarities (Google Gemini / OpenAI GPT).
"""

import os
from typing import Dict, List, Optional, Union, Tuple, Any
from collections import Counter
import numpy as np

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from google import genai
except ImportError:
    genai = None

from .base import BaseMatcher
from src.models.blip import BLIPInterface
from src.models.clip import CLIPInterface
from src.utils import compute_dynamic_alpha


_EMBEDDING_CACHE: Dict[str, np.ndarray] = {}


class BaseFusionMatcher(BaseMatcher):
    """Base class for multimodal visual + textual LLM fusion matching."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        alpha: Optional[float] = None,
        use_dynamic_alpha: bool = True,
        normalize_scores: bool = True,
        embedding_provider: str = "google",
        embedding_model: str = "gemini-embedding-001",
        **kwargs,
    ):
        """
        Initialize BaseFusionMatcher.

        Args:
            openai_api_key: OpenAI API key (for openai text embeddings)
            google_api_key: Google Gemini API key (for google text embeddings)
            alpha: Static weight for visual score in [0.0, 1.0]. If None or use_dynamic_alpha=True,
                   computed dynamically via entropy.
            use_dynamic_alpha: If True, dynamically compute alpha via distribution entropy.
            normalize_scores: If True, normalize scores before fusion
            embedding_provider: 'google' or 'openai'
            embedding_model: Embedding model name
        """
        super().__init__(normalize_scores=normalize_scores)

        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.google_api_key = (
            google_api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        )

        # Allow text_encoder_provider/model aliases
        self.embedding_provider = kwargs.get(
            "text_encoder_provider", embedding_provider
        ).lower()
        self.embedding_model = kwargs.get("text_encoder_model", embedding_model)

        self.openai_client = None
        if self.openai_api_key and OpenAI is not None:
            self.openai_client = OpenAI(api_key=self.openai_api_key)

        self.google_client = None
        if self.google_api_key and genai is not None:
            self.google_client = genai.Client(api_key=self.google_api_key)

        self.alpha = alpha
        self.use_dynamic_alpha = use_dynamic_alpha
        self.last_alpha = alpha
        self.last_diagnostics = {}

        # Knowledge base cache
        self.visual_kb_cache = None
        self.text_kb_cache = None

    def get_text_embedding(self, text: str, model: Optional[str] = None) -> np.ndarray:
        """
        Get text embedding from selected provider (Google or OpenAI).

        Args:
            text: Input text
            model: Optional model override

        Returns:
            L2-normalized embedding vector as numpy array
        """
        model_to_use = model or self.embedding_model
        cache_key = f"{self.embedding_provider}::{model_to_use}::{text}"
        if cache_key in _EMBEDDING_CACHE:
            return _EMBEDDING_CACHE[cache_key]

        if self.embedding_provider == "google":
            if self.google_client is None:
                raise ValueError("Google GenAI client not initialized. Check GOOGLE_API_KEY / GEMINI_API_KEY.")
            result = self.google_client.models.embed_content(
                model=model_to_use,
                contents=text,
            )
            emb = np.array(result.embeddings[0].values, dtype=np.float32)
        elif self.embedding_provider == "openai":
            if self.openai_client is None:
                raise ValueError("OpenAI client not initialized. Check OPENAI_API_KEY.")
            response = self.openai_client.embeddings.create(
                model=model_to_use,
                input=text,
            )
            emb = np.array(response.data[0].embedding, dtype=np.float32)
        else:
            raise ValueError(f"Unknown embedding provider: {self.embedding_provider}. Use 'google' or 'openai'.")

        # L2 normalize
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm

        _EMBEDDING_CACHE[cache_key] = emb
        return emb

    def compute_visual_scores(
        self, image_path: str, knowledge_base: Dict[str, Dict]
    ) -> Dict[str, float]:
        """Compute visual scores for candidate species. Subclasses must implement."""
        raise NotImplementedError("Subclasses must implement compute_visual_scores.")

    def compute_textual_scores(
        self,
        image_descriptions: Union[str, List[str]],
        text_kb: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        """
        Compute textual similarity scores using embeddings.

        Args:
            image_descriptions: LLM description(s) of image
            text_kb: Dictionary of species -> text embeddings

        Returns:
            Dictionary of species -> textual score
        """
        if image_descriptions is None:
            image_descriptions = []
        elif isinstance(image_descriptions, str):
            image_descriptions = [image_descriptions]
        else:
            image_descriptions = [d for d in image_descriptions if d is not None]

        if not image_descriptions:
            image_descriptions = ["A photo of an animal in a camera trap."]

        all_scores = []
        for desc in image_descriptions:
            if not desc:
                continue
            desc_embedding = self.get_text_embedding(desc)
            scores = {}
            for species, kb_embedding in text_kb.items():
                norm_d = np.linalg.norm(desc_embedding)
                norm_k = np.linalg.norm(kb_embedding)
                if norm_d > 0 and norm_k > 0:
                    similarity = float(
                        np.dot(desc_embedding, kb_embedding) / (norm_d * norm_k)
                    )
                else:
                    similarity = 0.0
                scores[species] = similarity
            all_scores.append(scores)

        if not all_scores:
            return {sp: 0.0 for sp in text_kb.keys()}

        consolidated_scores = {}
        for species in text_kb.keys():
            avg_score = np.mean([s.get(species, 0.0) for s in all_scores])
            consolidated_scores[species] = float(avg_score)

        return consolidated_scores

    def fuse_scores(
        self,
        visual_scores: Dict[str, float],
        textual_scores: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Fuse visual and textual scores with dynamic entropy or static alpha.

        Args:
            visual_scores: Visual modality scores
            textual_scores: Textual modality scores

        Returns:
            Fused scores dictionary
        """
        if self.normalize_scores:
            visual_scores = self.normalize_score_dict(visual_scores)
            textual_scores = self.normalize_score_dict(textual_scores)

        if self.use_dynamic_alpha or self.alpha is None:
            effective_alpha, diagnostics = compute_dynamic_alpha(
                visual_scores, textual_scores
            )
            self.last_alpha = effective_alpha
            self.last_diagnostics = diagnostics
        else:
            effective_alpha = self.alpha
            self.last_alpha = effective_alpha

        fused_scores = {}
        all_species = set(visual_scores.keys()) | set(textual_scores.keys())

        for species in all_species:
            v_score = visual_scores.get(species, 0.0)
            t_score = textual_scores.get(species, 0.0)
            fused_scores[species] = (
                effective_alpha * v_score + (1.0 - effective_alpha) * t_score
            )

        return fused_scores

    def predict_species(
        self,
        image_path: str,
        image_description: str,
        knowledge_base: Dict[str, Dict],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Predict species using visual-textual fusion for a single description."""
        visual_scores = self.compute_visual_scores(image_path, knowledge_base)

        if self.text_kb_cache is None:
            self.text_kb_cache = {}
            for species, data in knowledge_base.items():
                text = (
                    data.get("vrs", data.get("description", ""))
                    if isinstance(data, dict)
                    else str(data)
                )
                if text:
                    self.text_kb_cache[species] = self.get_text_embedding(text)

        textual_scores = self.compute_textual_scores(
            image_description, self.text_kb_cache
        )
        fused_scores = self.fuse_scores(visual_scores, textual_scores)

        best_species = max(fused_scores.items(), key=lambda x: x[1])[0]
        confidence = float(fused_scores[best_species])
        top_matches = self.format_top_matches(fused_scores, top_k=top_k)

        return {
            "prediction": best_species,
            "confidence": confidence,
            "fusion_scores": fused_scores,
            "visual_scores": visual_scores,
            "textual_scores": textual_scores,
            "alpha": self.last_alpha,
            "top_matches": top_matches,
            "diagnostics": self.last_diagnostics,
        }

    def predict_with_voting(
        self,
        image_path: str,
        image_descriptions: List[str],
        knowledge_base: Dict[str, Dict],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Predict species aggregating predictions across multiple LLM captions."""
        if not image_descriptions:
            return self.predict_species(image_path, "", knowledge_base, top_k=top_k)

        visual_scores = self.compute_visual_scores(image_path, knowledge_base)

        if self.text_kb_cache is None:
            self.text_kb_cache = {}
            for species, data in knowledge_base.items():
                text = (
                    data.get("vrs", data.get("description", ""))
                    if isinstance(data, dict)
                    else str(data)
                )
                if text:
                    self.text_kb_cache[species] = self.get_text_embedding(text)

        textual_scores = self.compute_textual_scores(
            image_descriptions, self.text_kb_cache
        )
        fused_scores = self.fuse_scores(visual_scores, textual_scores)

        best_species = max(fused_scores.items(), key=lambda x: x[1])[0]
        confidence = float(fused_scores[best_species])
        top_matches = self.format_top_matches(fused_scores, top_k=top_k)

        return {
            "prediction": best_species,
            "confidence": confidence,
            "fusion_scores": fused_scores,
            "visual_scores": visual_scores,
            "textual_scores": textual_scores,
            "alpha": self.last_alpha,
            "top_matches": top_matches,
            "diagnostics": self.last_diagnostics,
        }

    def clear_cache(self):
        """Clear cached embeddings."""
        self.visual_kb_cache = None
        self.text_kb_cache = None


class BLIPLLMFusionMatcher(BaseFusionMatcher):
    """Match species using fusion of BLIP visual VQA ranking and LLM textual scores."""

    def __init__(
        self,
        blip_model: str = "Salesforce/blip-vqa-base",
        blip_prefix: str = "camera trap image of an animal. ",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.blip = BLIPInterface(model_name=blip_model)
        self.blip_prefix = blip_prefix

    def compute_visual_scores(
        self, image_path: str, knowledge_base: Dict[str, Dict]
    ) -> Dict[str, float]:
        """Compute visual VQA log-likelihood ranking scores using BLIP."""
        class_answers = {}
        for species, data in knowledge_base.items():
            if isinstance(data, dict):
                answers = [species]
                vrs = data.get("vrs", "")
                if vrs:
                    for part in vrs.split("."):
                        p = part.strip().lower()
                        if p and len(p) > 2 and p not in answers:
                            answers.append(p)
                class_answers[species] = answers
            else:
                class_answers[species] = [species]

        return self.blip.compute_vqa_scores(
            image_path=image_path,
            class_answers=class_answers,
            question="what animal is in this image?",
        )


class CLIPLLMFusionMatcher(BaseFusionMatcher):
    """Match species using fusion of CLIP visual embeddings and LLM textual scores."""

    def __init__(
        self,
        clip_model: str = "ViT-L/14",
        clip_prefix: str = "camera trap image of an animal. ",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.clip = CLIPInterface(model_name=clip_model)
        self.clip_prefix = clip_prefix

    def compute_visual_scores(
        self, image_path: str, knowledge_base: Dict[str, Dict]
    ) -> Dict[str, float]:
        """Compute visual similarity scores using CLIP embeddings."""
        if self.visual_kb_cache is None:
            self.visual_kb_cache = self.clip.encode_knowledge_base(
                knowledge_base, prefix=self.clip_prefix
            )

        image_embedding = self.clip.encode_image(image_path, normalize=True)
        visual_scores = {}
        for species, kb_embedding in self.visual_kb_cache.items():
            similarity = float(np.dot(image_embedding, kb_embedding))
            visual_scores[species] = similarity

        return visual_scores
