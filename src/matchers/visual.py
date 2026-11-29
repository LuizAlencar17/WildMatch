"""
Pure Visual Matchers for WildMatch.
Provides zero-shot visual similarity and VQA candidate ranking without language models.
"""

from typing import Dict, List, Optional, Any
import numpy as np

from .base import BaseMatcher
from src.models.blip import BLIPInterface
from src.models.clip import CLIPInterface


class BLIPMatcher(BaseMatcher):
    """Zero-shot species classification using BLIP VQA candidate ranking."""

    def __init__(
        self,
        blip_model: str = "Salesforce/blip-vqa-base",
        normalize_scores: bool = True,
        blip_prefix: str = "a camera trap image of an animal. ",
    ):
        super().__init__(normalize_scores=normalize_scores)
        self.blip = BLIPInterface(model_name=blip_model)
        self.blip_prefix = blip_prefix

    def compute_scores(
        self, image_path: str, knowledge_base: Dict[str, Dict]
    ) -> Dict[str, float]:
        """Compute VQA candidate answer scores."""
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
            question="what animal is this?",
        )

    def match(
        self,
        image_path: str,
        knowledge_base: Dict[str, Dict],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Run BLIP VQA matching for candidate species."""
        scores = self.compute_scores(image_path, knowledge_base)

        normalized_scores = (
            self.normalize_score_dict(scores) if self.normalize_scores else scores
        )

        best_species = max(normalized_scores.items(), key=lambda x: x[1])[0]
        confidence = float(normalized_scores[best_species])
        top_matches = self.format_top_matches(normalized_scores, top_k=top_k)

        return {
            "prediction": best_species,
            "confidence": confidence,
            "visual_scores": normalized_scores,
            "top_matches": top_matches,
        }


class CLIPMatcher(BaseMatcher):
    """Zero-shot species classification using pure CLIP visual embeddings."""

    def __init__(
        self,
        clip_model: str = "ViT-L/14",
        normalize_scores: bool = True,
        clip_prefix: str = "camera trap image of an animal. ",
    ):
        super().__init__(normalize_scores=normalize_scores)
        self.clip = CLIPInterface(model_name=clip_model)
        self.clip_prefix = clip_prefix
        self.visual_kb_cache = None

    def compute_scores(
        self, image_path: str, knowledge_base: Dict[str, Dict]
    ) -> Dict[str, float]:
        """Compute visual similarity scores using CLIP."""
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

    def match(
        self,
        image_path: str,
        knowledge_base: Dict[str, Dict],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Run pure CLIP visual matching."""
        scores = self.compute_scores(image_path, knowledge_base)

        normalized_scores = (
            self.normalize_score_dict(scores) if self.normalize_scores else scores
        )

        best_species = max(normalized_scores.items(), key=lambda x: x[1])[0]
        confidence = float(normalized_scores[best_species])
        top_matches = self.format_top_matches(normalized_scores, top_k=top_k)

        return {
            "prediction": best_species,
            "confidence": confidence,
            "visual_scores": normalized_scores,
            "top_matches": top_matches,
        }
