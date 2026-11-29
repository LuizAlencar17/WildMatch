"""
CLIP-LLM Fusion Matcher.
Combines visual CLIP scores with textual LLM scores for species matching.
Supports Google Gemini / text embeddings, ModernBERT, and OpenAI embeddings.
"""

import os
import time
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from collections import Counter
import torch

from .matcher_blip_llm_fusion import _EMBEDDING_CACHE

try:
    from transformers import AutoTokenizer, AutoModelForMaskedLM
except ImportError:
    AutoTokenizer, AutoModelForMaskedLM = None, None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from google import genai
except ImportError:
    genai = None

from .clip_interface import CLIPInterface
from .utils import compute_dynamic_alpha


class CLIPLLMFusionMatcher:
    """Match species using fusion of CLIP visual and LLM textual scores."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        clip_model: str = "ViT-L/14",
        alpha: Optional[float] = None,
        use_dynamic_alpha: bool = True,
        normalize_scores: bool = True,
        clip_prefix: str = "camera trap image of an animal. ",
        text_encoder_provider: str = "google",
        text_encoder_model: str = "gemini-embedding-001",
    ):
        """
        Initialize CLIP-LLM Fusion Matcher.

        Args:
            openai_api_key: OpenAI API key (for openai embedding provider)
            google_api_key: Google Gemini API key (for google embedding provider)
            clip_model: CLIP model variant
            alpha: Weight for visual score (1-alpha for textual). If None or use_dynamic_alpha is True,
                   alpha is calculated dynamically based on score distribution entropy.
            use_dynamic_alpha: If True, dynamically compute alpha via distribution entropy.
            normalize_scores: If True, normalize scores before fusion
            clip_prefix: Prefix for CLIP text encoding
            text_encoder_provider: 'google', 'modernbert' (or 'local'), or 'openai'
            text_encoder_model: Model name for text embeddings
        """
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.google_api_key = (
            google_api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

        self.clip = CLIPInterface(model_name=clip_model)
        self.alpha = alpha
        self.use_dynamic_alpha = use_dynamic_alpha
        self.last_alpha = alpha
        self.last_diagnostics = {}
        self.normalize_scores = normalize_scores
        self.clip_prefix = clip_prefix

        self.text_encoder_provider = text_encoder_provider.lower()
        self.text_encoder_model = text_encoder_model

        self.google_client = None
        self.openai_client = None
        self.tokenizer = None
        self.text_encoder = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.text_encoder_provider == "google":
            if self.google_api_key and genai is not None:
                self.google_client = genai.Client(api_key=self.google_api_key)
        elif self.text_encoder_provider in ("modernbert", "local"):
            if AutoTokenizer is not None and AutoModelForMaskedLM is not None:
                self.tokenizer = AutoTokenizer.from_pretrained(text_encoder_model)
                self.text_encoder = AutoModelForMaskedLM.from_pretrained(text_encoder_model)
                self.text_encoder.to(self.device)
                self.text_encoder.eval()
        elif self.text_encoder_provider == "openai":
            if self.openai_api_key and OpenAI is not None:
                self.openai_client = OpenAI(api_key=self.openai_api_key)

        # Cache for embeddings
        self.clip_kb_cache = None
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

    def get_text_embedding(self, text: str, model: Optional[str] = None) -> np.ndarray:
        """
        Get text embedding based on configured provider.

        Args:
            text: Input text
            model: Optional model override

        Returns:
            Embedding vector (normalized)
        """
        model_to_use = model or self.text_encoder_model
        cache_key = f"{self.text_encoder_provider}::{model_to_use}::{text}"
        if cache_key in _EMBEDDING_CACHE:
            return _EMBEDDING_CACHE[cache_key]

        if self.text_encoder_provider == "google":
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

        elif self.text_encoder_provider in ("modernbert", "local"):
            if self.tokenizer is None or self.text_encoder is None:
                raise ValueError("ModernBERT tokenizer or model not initialized.")
            inputs = self.tokenizer(
                text, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            with torch.no_grad():
                outputs = self.text_encoder(**inputs)
                embeddings = outputs.last_hidden_state.mean(dim=1)
            embedding = embeddings.cpu().numpy()[0]
            norm = np.linalg.norm(embedding)
            return embedding / norm if norm > 0 else embedding

        elif self.text_encoder_provider == "openai":
            if self.openai_client is None:
                raise ValueError("OpenAI client not initialized. Set OPENAI_API_KEY.")
            model_to_use = model or self.text_encoder_model or "text-embedding-3-small"
            response = self.openai_client.embeddings.create(
                input=text, model=model_to_use
            )
            emb = np.array(response.data[0].embedding, dtype=np.float32)
            norm = np.linalg.norm(emb)
            return emb / norm if norm > 0 else emb

        else:
            raise ValueError(f"Unknown text_encoder_provider: {self.text_encoder_provider}")

    def compute_visual_scores(
        self, image_path: str, clip_kb: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compute visual similarity scores using CLIP.

        Args:
            image_path: Path to image
            clip_kb: Dictionary of species -> CLIP text embeddings

        Returns:
            Dictionary of species -> visual score
        """
        # Encode image with CLIP
        image_embedding = self.clip.encode_image(image_path, normalize=True)

        # Compute similarities
        visual_scores = {}
        for species, text_embedding in clip_kb.items():
            similarity = self.clip.compute_similarity(image_embedding, text_embedding)
            visual_scores[species] = float(similarity)

        return visual_scores

    def compute_textual_scores(
        self, image_descriptions: Union[str, List[str]], text_kb: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compute textual similarity scores using embeddings from multiple descriptions.
        Consolidates all descriptions by averaging their scores and normalizing to [0, 1].

        Args:
            image_descriptions: Single description or list of LLM descriptions of image
            text_kb: Dictionary of species -> text embeddings

        Returns:
            Dictionary of species -> consolidated normalized textual score
        """
        if image_descriptions is None:
            image_descriptions = []
        elif isinstance(image_descriptions, str):
            image_descriptions = [image_descriptions]
        else:
            image_descriptions = [d for d in image_descriptions if d is not None]

        if not image_descriptions:
            image_descriptions = ["A photo of an animal in a camera trap."]

        # Compute scores for each description
        all_scores = []
        for image_description in image_descriptions:
            if not image_description:
                continue
            desc_embedding = self.get_text_embedding(image_description)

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

        # Consolidate scores by averaging across all descriptions
        consolidated_scores = {}
        for species in text_kb.keys():
            avg_score = np.mean([s.get(species, 0.0) for s in all_scores])
            consolidated_scores[species] = float(avg_score)

        # Normalize consolidated scores to [0, 1]
        normalized_scores = self.normalize_score_dict(consolidated_scores)

        return normalized_scores

    def fuse_scores(
        self,
        visual_scores: Dict[str, float],
        textual_scores: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Fuse visual and textual scores.

        Args:
            visual_scores: CLIP-based visual scores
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
        image_descriptions: Union[str, List[str]],
        knowledge_base: Dict[str, Dict],
        top_k: int = 5,
    ) -> Dict:
        """
        Predict species using CLIP-LLM fusion with consolidated textual scores.

        Args:
            image_path: Path to image
            image_descriptions: List or single LLM-generated description(s)
            knowledge_base: Knowledge base with species info
            top_k: Number of top matches to return

        Returns:
            Prediction result dictionary
        """
        if isinstance(image_descriptions, str):
            image_descriptions = [image_descriptions]

        # Prepare CLIP KB (cache if not done)
        if self.clip_kb_cache is None:
            self.clip_kb_cache = self.clip.encode_knowledge_base(
                knowledge_base, prefix=self.clip_prefix
            )

        # Prepare text KB (cache if not done)
        if self.text_kb_cache is None:
            self.text_kb_cache = {}
            for species, data in knowledge_base.items():
                kb_text = data.get("vrs", data.get("description", ""))
                if kb_text:
                    self.text_kb_cache[species] = self.get_text_embedding(kb_text)

        # Compute visual scores
        visual_scores = self.compute_visual_scores(image_path, self.clip_kb_cache)

        # Compute consolidated textual scores from all descriptions
        textual_scores = self.compute_textual_scores(
            image_descriptions, self.text_kb_cache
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
            "image_descriptions": image_descriptions,
        }

    def predict_with_voting(
        self,
        image_path: str,
        image_descriptions: List[str],
        knowledge_base: Dict[str, Dict],
    ) -> Dict:
        """
        Predict with consolidated scoring from multiple descriptions.

        Args:
            image_path: Path to image
            image_descriptions: List of LLM descriptions
            knowledge_base: Knowledge base

        Returns:
            Voting result dictionary (adapted for consolidated approach)
        """
        if not image_descriptions:
            return {
                "prediction": None,
                "confidence": 0.0,
                "vote_counts": {},
                "individual_results": [],
            }

        # Use consolidated prediction with all descriptions
        result = self.predict_species(image_path, image_descriptions, knowledge_base)

        prediction = result["prediction"]

        return {
            "prediction": prediction,
            "confidence": result["confidence"],
            "vote_counts": {prediction: 1} if prediction else {},
            "all_predictions": [prediction] if prediction else [],
            "avg_final_score": result["final_score"],
            "final_score": result["final_score"],
            "top_matches": result.get("top_matches", []),
            "individual_results": [result],
            "textual_scores": result["textual_scores"],
            "visual_scores": result["visual_scores"],
        }

    def clear_cache(self):
        """Clear embedding caches."""
        self.clip_kb_cache = None
        self.text_kb_cache = None
