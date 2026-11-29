"""
BLIP-LLM Fusion Matcher.
Combines visual BLIP scores with textual LLM scores for species matching.
Supports both Google Gemini / text embeddings and OpenAI embeddings.
"""

import os
import time
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from collections import Counter

# Global in-memory cache for text embeddings across instances and runs
_EMBEDDING_CACHE: Dict[str, np.ndarray] = {}

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from google import genai
except ImportError:
    genai = None

from .blip_interface import BLIPInterface
from .utils import compute_dynamic_alpha


class BLIPLLMFusionMatcher:
    """Match species using fusion of BLIP visual and LLM textual scores."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        blip_model: str = "Salesforce/blip-vqa-base",
        alpha: Optional[float] = None,
        use_dynamic_alpha: bool = True,
        normalize_scores: bool = True,
        blip_prefix: str = "camera trap image of an animal. ",
        embedding_provider: str = "google",
        embedding_model: str = "gemini-embedding-001",
    ):
        """
        Initialize BLIP-LLM Fusion Matcher.

        Args:
            openai_api_key: OpenAI API key for embeddings
            google_api_key: Google Gemini API key for embeddings
            blip_model: BLIP model variant (default: "Salesforce/blip-vqa-base")
            alpha: Weight for visual score (1-alpha for textual). If None or use_dynamic_alpha is True,
                   computed dynamically via entropy.
            use_dynamic_alpha: If True, dynamically compute alpha via distribution entropy.
            normalize_scores: If True, normalize scores before fusion
            blip_prefix: Prefix for BLIP text encoding
            embedding_provider: 'google' or 'openai'
            embedding_model: Model name for embeddings (e.g. 'gemini-embedding-001', 'text-embedding-3-small')
        """
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.google_api_key = (
            google_api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

        self.embedding_provider = embedding_provider.lower()
        self.embedding_model = embedding_model

        self.openai_client = None
        if self.openai_api_key and OpenAI is not None:
            self.openai_client = OpenAI(api_key=self.openai_api_key)

        self.google_client = None
        if self.google_api_key and genai is not None:
            self.google_client = genai.Client(api_key=self.google_api_key)

        # Backward compatibility
        self.client = self.openai_client

        self.blip = BLIPInterface(model_name=blip_model)
        self.alpha = alpha
        self.use_dynamic_alpha = use_dynamic_alpha
        self.last_alpha = alpha
        self.last_diagnostics = {}
        self.normalize_scores = normalize_scores
        self.blip_prefix = blip_prefix

        # Cache for embeddings
        self.blip_kb_cache = None
        self.text_kb_cache = None

    def normalize_score_dict(self, scores: Dict[str, float]) -> Dict[str, float]:
        """
        Normalize scores to [0, 1] range.

        Args:
            scores: Dictionary of species -> score

        Returns:
            Normalized scores
        """
        if not scores:
            return scores

        values = np.array(list(scores.values()))
        min_val = values.min()
        max_val = values.max()

        if max_val - min_val == 0:
            return {k: 1.0 for k in scores.keys()}

        return {k: float((v - min_val) / (max_val - min_val)) for k, v in scores.items()}

    def get_text_embedding(
        self, text: str, model: Optional[str] = None
    ) -> np.ndarray:
        """
        Get text embedding from selected provider (Google or OpenAI).

        Args:
            text: Input text
            model: Optional model override

        Returns:
            Normalized embedding vector as numpy array
        """
        model_to_use = model or self.embedding_model
        cache_key = f"{self.embedding_provider}::{model_to_use}::{text}"
        if cache_key in _EMBEDDING_CACHE:
            return _EMBEDDING_CACHE[cache_key]

        if self.embedding_provider == "google":
            if self.google_client is None:
                raise ValueError(
                    "Google GenAI client not initialized. Set GOOGLE_API_KEY or GEMINI_API_KEY."
                )
            response = None
            for attempt in range(6):
                try:
                    response = self.google_client.models.embed_content(
                        model=model_to_use,
                        contents=text,
                    )
                    break
                except Exception as e:
                    err_str = str(e)
                    if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str:
                        wait = min(35, (attempt + 1) * 6)
                        print(f"⏳ Embedding rate limit reached. Waiting {wait}s (attempt {attempt+1}/6)...")
                        time.sleep(wait)
                    else:
                        raise e
            if response is None:
                raise RuntimeError("Failed to compute embedding after retries due to rate limits.")

            if hasattr(response, "embeddings") and response.embeddings:
                emb_values = response.embeddings[0].values
            elif hasattr(response, "embedding") and response.embedding:
                emb_values = response.embedding.values
            else:
                raise ValueError(f"Unexpected response structure from embed_content: {response}")
            emb = np.array(emb_values, dtype=np.float32)
            norm = np.linalg.norm(emb)
            normalized_emb = emb / norm if norm > 0 else emb
            _EMBEDDING_CACHE[cache_key] = normalized_emb
            return normalized_emb

        else:
            if self.openai_client is None:
                raise ValueError(
                    "OpenAI client not initialized. Set OPENAI_API_KEY."
                )
            response = self.openai_client.embeddings.create(
                input=text, model=model_to_use
            )
            emb = np.array(response.data[0].embedding, dtype=np.float32)
            norm = np.linalg.norm(emb)
            return emb / norm if norm > 0 else emb

    def compute_visual_scores(
        self, image_path: str, blip_kb: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compute visual similarity scores using BLIP.

        Args:
            image_path: Path to image
            blip_kb: Dictionary of species -> BLIP text embeddings

        Returns:
            Dictionary of species -> visual score
        """
        # Encode image with BLIP
        image_embedding = self.blip.encode_image(image_path, normalize=True)

        # Compute similarities
        visual_scores = {}
        for species, text_embedding in blip_kb.items():
            similarity = self.blip.compute_similarity(image_embedding, text_embedding)
            visual_scores[species] = float(similarity)

        return visual_scores

    def compute_textual_scores(
        self,
        image_descriptions: Union[str, List[str]],
        text_kb: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        """
        Compute textual similarity scores using embeddings.
        Supports single description or list of descriptions (averaged).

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
                    similarity = float(np.dot(desc_embedding, kb_embedding) / (norm_d * norm_k))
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
        Fuse visual and textual scores.

        Args:
            visual_scores: BLIP-based visual scores
            textual_scores: Embedding-based textual scores

        Returns:
            Fused scores
        """
        # Normalize if requested
        if self.normalize_scores:
            visual_scores = self.normalize_score_dict(visual_scores)
            textual_scores = self.normalize_score_dict(textual_scores)

        # Determine alpha (dynamic entropy-based or static)
        if self.use_dynamic_alpha or self.alpha is None:
            effective_alpha, diagnostics = compute_dynamic_alpha(
                visual_scores, textual_scores
            )
            self.last_alpha = effective_alpha
            self.last_diagnostics = diagnostics
        else:
            effective_alpha = self.alpha
            self.last_alpha = effective_alpha

        # Combine scores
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
    ) -> Dict:
        """
        Predict species using BLIP-LLM fusion for a single description.

        Args:
            image_path: Path to image
            image_description: LLM-generated description
            knowledge_base: Knowledge base with species info
            top_k: Number of top matches to return

        Returns:
            Prediction result dictionary
        """
        # Prepare BLIP KB (cache if not done)
        if self.blip_kb_cache is None:
            self.blip_kb_cache = self.blip.encode_knowledge_base(
                knowledge_base, prefix=self.blip_prefix
            )

        # Prepare text KB (cache if not done)
        if self.text_kb_cache is None:
            self.text_kb_cache = {}
            for species, data in knowledge_base.items():
                kb_text = data.get("vrs", data.get("description", ""))
                if kb_text:
                    self.text_kb_cache[species] = self.get_text_embedding(kb_text)

        # Compute visual scores
        visual_scores = self.compute_visual_scores(image_path, self.blip_kb_cache)

        # Compute textual scores
        textual_scores = self.compute_textual_scores(
            image_description, self.text_kb_cache
        )

        # Fuse scores
        final_scores = self.fuse_scores(visual_scores, textual_scores)

        # Get top matches
        sorted_species = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        top_matches = sorted_species[:top_k]

        # Best prediction
        best_species, best_score = top_matches[0] if top_matches else (None, 0.0)

        # Compute confidence
        if len(top_matches) > 1:
            second_score = top_matches[1][1]
            confidence = (
                best_score / (best_score + second_score)
                if (best_score + second_score) > 0
                else 0.5
            )
        else:
            confidence = best_score

        return {
            "prediction": best_species,
            "confidence": confidence,
            "final_score": best_score,
            "top_matches": top_matches,
            "visual_scores": visual_scores,
            "textual_scores": textual_scores,
            "image_description": image_description,
        }

    def predict_with_voting(
        self,
        image_path: str,
        image_descriptions: List[str],
        knowledge_base: Dict[str, Dict],
    ) -> Dict:
        """
        Predict with self-consistency (multiple descriptions).

        Args:
            image_path: Path to image
            image_descriptions: List of LLM descriptions
            knowledge_base: Knowledge base

        Returns:
            Voting result dictionary
        """
        predictions = []
        all_results = []

        # Predict for each description
        for desc in image_descriptions:
            if not desc:
                continue
            result = self.predict_species(image_path, desc, knowledge_base)
            predictions.append(result["prediction"])
            all_results.append(result)

        if not predictions:
            return {
                "prediction": None,
                "confidence": 0.0,
                "vote_counts": {},
                "all_predictions": [],
                "individual_results": [],
            }

        # Majority voting
        vote_counts = Counter(predictions)
        best_species, best_count = vote_counts.most_common(1)[0]
        confidence = best_count / len(predictions)

        # Average final score for winning species
        avg_score = np.mean(
            [r["final_score"] for r in all_results if r["prediction"] == best_species]
        )

        return {
            "prediction": best_species,
            "confidence": confidence,
            "vote_counts": dict(vote_counts),
            "all_predictions": predictions,
            "avg_final_score": float(avg_score),
            "individual_results": all_results,
            "textual_scores": all_results[0].get("textual_scores", {}) if all_results else {},
            "visual_scores": all_results[0].get("visual_scores", {}) if all_results else {},
        }

    def clear_cache(self):
        """Clear embedding caches."""
        self.blip_kb_cache = None
        self.text_kb_cache = None
